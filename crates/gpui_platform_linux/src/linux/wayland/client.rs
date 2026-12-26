use std::{
    cell::{RefCell, RefMut},
    fs::File,
    mem,
    ops::Range,
    os::{
        fd::{AsRawFd, BorrowedFd, FromRawFd as _, OwnedFd, RawFd},
        unix::net::UnixStream,
    },
    path::PathBuf,
    rc::{Rc, Weak},
    time::{Duration, Instant},
};

use anyhow::Context as _;
use ashpd::WindowIdentifier;
use calloop::{
    LoopHandle, RegistrationToken,
    ping::Ping,
    timer::{TimeoutAction, Timer},
};
use calloop_wayland_source::WaylandSource;
use filedescriptor::{FileDescriptor, Pipe};
use futures::{FutureExt as _, channel::oneshot, future::Shared};
use gpui_util::{ResultExt as _, collections::FxHashMap};
use wayland_backend::client::ObjectId;
use wayland_backend::protocol::WEnum;
use wayland_client::event_created_child;
use wayland_client::globals::{GlobalList, GlobalListContents, registry_queue_init};
use wayland_client::protocol::wl_callback::{self, WlCallback};
use wayland_client::protocol::wl_data_device_manager::DndAction;
use wayland_client::protocol::wl_data_offer::WlDataOffer;
use wayland_client::protocol::wl_pointer::AxisSource;
use wayland_client::protocol::{
    wl_data_device, wl_data_device_manager, wl_data_offer, wl_data_source, wl_output, wl_region,
};
use wayland_client::{
    Connection, Dispatch, Proxy, QueueHandle, delegate_noop,
    protocol::{
        wl_buffer, wl_compositor, wl_keyboard, wl_pointer, wl_registry, wl_seat, wl_shm,
        wl_shm_pool, wl_surface, wl_touch,
    },
};
use wayland_protocols::ext::background_effect::v1::client::{
    ext_background_effect_manager_v1, ext_background_effect_surface_v1,
};
use wayland_protocols::wp::pointer_gestures::zv1::client::{
    zwp_pointer_gesture_hold_v1, zwp_pointer_gesture_pinch_v1, zwp_pointer_gestures_v1,
};
use wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1::{
    self, ZwpPrimarySelectionOfferV1,
};
use wayland_protocols::wp::primary_selection::zv1::client::{
    zwp_primary_selection_device_manager_v1, zwp_primary_selection_device_v1,
    zwp_primary_selection_source_v1,
};
use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_v3::{
    ContentHint, ContentPurpose,
};
use wayland_protocols::wp::text_input::zv3::client::{
    zwp_text_input_manager_v3, zwp_text_input_v3,
};
use wayland_protocols::wp::viewporter::client::{wp_viewport, wp_viewporter};
use wayland_protocols::xdg::activation::v1::client::{xdg_activation_token_v1, xdg_activation_v1};
use wayland_protocols::xdg::decoration::zv1::client::{
    zxdg_decoration_manager_v1, zxdg_toplevel_decoration_v1,
};
use wayland_protocols::xdg::shell::client::{
    xdg_popup, xdg_positioner, xdg_surface, xdg_toplevel, xdg_wm_base,
};
use wayland_protocols::xdg::system_bell::v1::client::xdg_system_bell_v1;
use wayland_protocols::xdg::xdg_output::zv1::client::{zxdg_output_manager_v1, zxdg_output_v1};
use wayland_protocols::{
    wp::cursor_shape::v1::client::{wp_cursor_shape_device_v1, wp_cursor_shape_manager_v1},
    xdg::dialog::v1::client::xdg_wm_dialog_v1::{self, XdgWmDialogV1},
};
use wayland_protocols::{
    wp::fractional_scale::v1::client::{wp_fractional_scale_manager_v1, wp_fractional_scale_v1},
    xdg::dialog::v1::client::xdg_dialog_v1::XdgDialogV1,
};
use wayland_protocols_plasma::blur::client::{org_kde_kwin_blur, org_kde_kwin_blur_manager};
use wayland_protocols_wlr::layer_shell::v1::client::{zwlr_layer_shell_v1, zwlr_layer_surface_v1};
use xkbcommon::xkb::ffi::XKB_KEYMAP_FORMAT_TEXT_V1;
use xkbcommon::xkb::{self, KEYMAP_COMPILE_NO_FLAGS, Keycode};

use super::{
    display::{WaylandDisplay, refresh_interval_from_millihertz},
    window::WaylandWindowStatePtr,
};

use super::cpu_surface::BufferAvailability;
use crate::linux::RendererContext;
use crate::linux::dropped_content::{DragContent, deliver_entries, has_delivered};
use crate::linux::finger_scroll::{FingerScroll, PIXELS_PER_UNIT};
use crate::linux::{
    ClickState, ComposeField, ComposeLoader, DragOffer, ImeInput, LinuxCommon, LinuxKeyboardLayout,
    PIPE_READ_TIMEOUT, SCROLL_LINES, TRANSFER_TIME, TitlebarDoubleClick, apply_composed_text,
    capslock_from_xkb, copy_fd, cursor_style_to_icon_names, external_drag_offer,
    keystroke_from_xkb, keystroke_underlying_dead_key, modifiers_from_xkb, new_xkb_context,
    open_uri_internal, paths_from_uri_list, pinch_delta, read_fd_with_limit, reveal_path_internal,
    take_compose_state,
    wayland::{
        clipboard::{
            Clipboard, DataOffer, FILE_LIST_MIME_TYPE, TEXT_MIME_TYPES, push_offer, remove_offer,
        },
        cursor::Cursor,
        serial::{ActivationContext, Serial, SerialKind, SerialTracker},
        to_shape,
        window::WaylandWindow,
    },
    xdg_desktop_portal::{Event as XDPEvent, XDPEventSource},
};
use gpui::{
    AnyWindowHandle, BackgroundExecutor, Bounds, Capslock, CursorStyle, DevicePixels,
    ExternalContent, ExternalDragPayload, FileDropEvent, ForegroundExecutor, GraphicalEnvironment,
    KeyDownEvent, KeyUpEvent, Keystroke, Modifiers, ModifiersChangedEvent, MouseButton,
    MouseDownEvent, MouseExitEvent, MouseMoveEvent, MouseUpEvent, NavigationDirection, Pixels,
    PlatformDisplay, PlatformFrameSignal, PlatformInput, PlatformKeyboardLayout, PlatformWindow,
    Point, PromisedFiles, ScrollDelta, ScrollEvent, ScrollSource, SharedString, Size, Task,
    TouchPhase, Touches, WindowAppearance, WindowButtonLayout, WindowKind, WindowParams, point,
    popup::PopupOptions, px, size,
};
use gpui_renderer_wgpu::CompositorGpuHint;
use wayland_protocols::wp::linux_dmabuf::zv1::client::{
    zwp_linux_dmabuf_feedback_v1, zwp_linux_dmabuf_v1,
};

#[cfg(test)]
mod protocol_tests;

/// Used to convert evdev scancode to xkb scancode
const MIN_KEYCODE: u32 = 8;

const UNKNOWN_KEYBOARD_LAYOUT_NAME: SharedString = SharedString::new_static("unknown");
const XDG_ACTIVATION_TOKEN_ENV_VAR: &str = "XDG_ACTIVATION_TOKEN";

mod tablet;
#[cfg(test)]
mod tablet_tests;
#[cfg(test)]
mod touch_tests;
#[cfg(test)]
mod window_shape_tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImeCursorRectangle {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

impl From<Bounds<Pixels>> for ImeCursorRectangle {
    fn from(bounds: Bounds<Pixels>) -> Self {
        Self {
            x: bounds.left().as_f32().floor() as i32,
            y: bounds.top().as_f32().floor() as i32,
            width: bounds.size.width.as_f32().ceil() as i32,
            height: bounds.size.height.as_f32().ceil() as i32,
        }
    }
}

trait ImeCursorRectangleSink {
    fn set_ime_cursor_rectangle(&self, x: i32, y: i32, width: i32, height: i32);
    fn commit_ime_state(&self);
}

impl ImeCursorRectangleSink for zwp_text_input_v3::ZwpTextInputV3 {
    fn set_ime_cursor_rectangle(&self, x: i32, y: i32, width: i32, height: i32) {
        self.set_cursor_rectangle(x, y, width, height);
    }

    fn commit_ime_state(&self) {
        self.commit();
    }
}

fn set_ime_cursor_rectangle(
    text_input: &impl ImeCursorRectangleSink,
    cursor_rectangle: ImeCursorRectangle,
) {
    text_input.set_ime_cursor_rectangle(
        cursor_rectangle.x,
        cursor_rectangle.y,
        cursor_rectangle.width,
        cursor_rectangle.height,
    );
}

fn update_ime_cursor_rectangle(
    text_input: &impl ImeCursorRectangleSink,
    last_ime_cursor_rectangle: &mut Option<ImeCursorRectangle>,
    bounds: Bounds<Pixels>,
) -> bool {
    let cursor_rectangle = ImeCursorRectangle::from(bounds);
    if *last_ime_cursor_rectangle == Some(cursor_rectangle) {
        return false;
    }

    *last_ime_cursor_rectangle = Some(cursor_rectangle);
    set_ime_cursor_rectangle(text_input, cursor_rectangle);
    text_input.commit_ime_state();
    true
}

fn set_ime_cursor_rectangle_after_done(
    text_input: &impl ImeCursorRectangleSink,
    last_ime_cursor_rectangle: &mut Option<ImeCursorRectangle>,
    bounds: Bounds<Pixels>,
    should_commit: bool,
) -> bool {
    if should_commit {
        update_ime_cursor_rectangle(text_input, last_ime_cursor_rectangle, bounds)
    } else {
        set_ime_cursor_rectangle(text_input, ImeCursorRectangle::from(bounds));
        false
    }
}

/// Pacing for retry ticks: a fixed 60Hz interval. Retries only occur for throttled or
/// failed-present frames, so matching the output's actual refresh rate wouldn't be observable.
const FRAME_RETRY_INTERVAL: Duration = Duration::from_micros(16_667);

pub(crate) fn take_startup_activation_token_from_environment() -> Option<String> {
    let token = std::env::var(XDG_ACTIVATION_TOKEN_ENV_VAR)
        .ok()
        .filter(|token| !token.is_empty());
    // Per the xdg-activation spec, so that programs we launch don't inherit the token.
    crate::linux::change_environment(XDG_ACTIVATION_TOKEN_ENV_VAR, None);
    token
}

/// Takes the Wayland connection that `WAYLAND_SOCKET` hands to this process, as libwayland does.
pub(crate) fn take_wayland_socket_from_environment() -> Option<UnixStream> {
    const WAYLAND_SOCKET_ENV_VAR: &str = "WAYLAND_SOCKET";
    let value = std::env::var_os(WAYLAND_SOCKET_ENV_VAR)?;
    // Removed so that programs we launch don't inherit it, as libwayland does.
    crate::linux::change_environment(WAYLAND_SOCKET_ENV_VAR, None);
    let Some(fd) = value
        .to_str()
        .and_then(|value| value.parse::<RawFd>().ok())
        .filter(|fd| *fd >= 0)
    else {
        log::error!("ignoring WAYLAND_SOCKET={value:?}, which is not a file descriptor");
        return None;
    };
    // SAFETY: the process that started us passes this descriptor for us to own. It is inherited
    // across exec, so mark it close-on-exec to keep it from programs we launch.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFD);
        if flags == -1 || libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) == -1 {
            log::error!(
                "ignoring WAYLAND_SOCKET={fd}: {}",
                std::io::Error::last_os_error()
            );
            return None;
        }
        Some(UnixStream::from_raw_fd(fd))
    }
}

#[derive(Clone)]
pub(crate) struct Globals {
    pub(super) qh: QueueHandle<WaylandClientStatePtr>,
    pub(super) activation: Option<xdg_activation_v1::XdgActivationV1>,
    pub(super) compositor: wl_compositor::WlCompositor,
    tablet_manager: Option<tablet::TabletManager>,
    cursor_shape_manager: Option<wp_cursor_shape_manager_v1::WpCursorShapeManagerV1>,
    data_device_manager: Option<wl_data_device_manager::WlDataDeviceManager>,
    primary_selection_manager:
        Option<zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1>,
    pub(super) wm_base: xdg_wm_base::XdgWmBase,
    pub(super) shm: wl_shm::WlShm,
    pub(super) viewporter: Option<wp_viewporter::WpViewporter>,
    fractional_scale_manager: Option<wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1>,
    pub(super) decoration_manager: Option<zxdg_decoration_manager_v1::ZxdgDecorationManagerV1>,
    pub(super) layer_shell: Option<zwlr_layer_shell_v1::ZwlrLayerShellV1>,
    pub(super) kde_blur_manager: Option<org_kde_kwin_blur_manager::OrgKdeKwinBlurManager>,
    pub(super) background_effects_manager:
        Option<ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1>,
    /// The sizes of the windows that the user can't resize, by surface.
    pub(super) fixed_sizes: Rc<RefCell<FxHashMap<ObjectId, Size<Pixels>>>>,
    text_input_manager: Option<zwp_text_input_manager_v3::ZwpTextInputManagerV3>,
    gesture_manager: Option<zwp_pointer_gestures_v1::ZwpPointerGesturesV1>,
    pub(super) dialog: Option<xdg_wm_dialog_v1::XdgWmDialogV1>,
    pub(super) system_bell: Option<xdg_system_bell_v1::XdgSystemBellV1>,
    xdg_output_manager: Option<zxdg_output_manager_v1::ZxdgOutputManagerV1>,
    pub(super) executor: ForegroundExecutor,
    pub(super) frame_ping: Ping,
}

impl Globals {
    /// Creates the devices through which `seat` uses the clipboard, the primary selection and
    /// drags.
    fn get_selection_devices(
        &self,
        seat: &wl_seat::WlSeat,
    ) -> (
        Option<wl_data_device::WlDataDevice>,
        Option<zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1>,
    ) {
        (
            self.data_device_manager
                .as_ref()
                .map(|manager| manager.get_data_device(seat, &self.qh, ())),
            self.primary_selection_manager
                .as_ref()
                .map(|manager| manager.get_device(seat, &self.qh, ())),
        )
    }

    pub(super) fn fractional_scale_manager(
        &self,
    ) -> Option<&wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1> {
        self.viewporter.as_ref()?;
        self.fractional_scale_manager.as_ref()
    }

    fn new(
        globals: GlobalList,
        executor: ForegroundExecutor,
        qh: QueueHandle<WaylandClientStatePtr>,
        frame_ping: Ping,
    ) -> anyhow::Result<Self> {
        let dialog_v = XdgWmDialogV1::interface().version;
        Ok(Globals {
            activation: globals.bind(&qh, 1..=1, ()).ok(),
            compositor: globals
                .bind(
                    &qh,
                    wl_surface::REQ_SET_BUFFER_SCALE_SINCE
                        ..=wl_surface::EVT_PREFERRED_BUFFER_SCALE_SINCE,
                    (),
                )
                .context("Wayland compositor does not provide a compatible wl_compositor")?,
            tablet_manager: globals.bind(&qh, 1..=1, ()).ok(),
            cursor_shape_manager: globals.bind(&qh, 1..=1, ()).ok(),
            data_device_manager: globals
                .bind(
                    &qh,
                    WL_DATA_DEVICE_MANAGER_VERSION..=WL_DATA_DEVICE_MANAGER_VERSION,
                    (),
                )
                .ok(),
            primary_selection_manager: globals.bind(&qh, 1..=1, ()).ok(),
            shm: globals
                .bind(&qh, 1..=1, ())
                .context("Wayland compositor does not provide wl_shm")?,
            // Accept any xdg_wm_base version up to 6, which added the `suspended`
            // toplevel state; older compositors bind at their own version.
            wm_base: globals
                .bind(&qh, 1..=6, ())
                .context("Wayland compositor does not provide xdg_wm_base")?,
            viewporter: globals.bind(&qh, 1..=1, ()).ok(),
            fractional_scale_manager: globals.bind(&qh, 1..=1, ()).ok(),
            decoration_manager: globals.bind(&qh, 1..=1, ()).ok(),
            layer_shell: globals.bind(&qh, 1..=5, ()).ok(),
            kde_blur_manager: globals.bind(&qh, 1..=1, ()).ok(),
            background_effects_manager: globals.bind(&qh, 1..=1, ()).ok(),
            fixed_sizes: Rc::default(),
            text_input_manager: globals.bind(&qh, 1..=1, ()).ok(),
            gesture_manager: globals.bind(&qh, 1..=3, ()).ok(),
            dialog: globals.bind(&qh, dialog_v..=dialog_v, ()).ok(),
            system_bell: globals.bind(&qh, 1..=1, ()).ok(),
            // Since version 3, `wl_output.done` ends its updates too.
            xdg_output_manager: globals.bind(&qh, 3..=3, ()).ok(),
            executor,
            qh,
            frame_ping,
        })
    }
}

#[derive(Default, Debug, Clone, PartialEq)]
struct InProgressOutput {
    name: Option<String>,
    scale: Option<i32>,
    position: Option<Point<Pixels>>,
    size: Option<Size<DevicePixels>>,
    logical_position: Option<Point<Pixels>>,
    logical_size: Option<Size<Pixels>>,
    xdg_output: Option<zxdg_output_v1::ZxdgOutputV1>,
    /// Whether the output is turned by 90 or 270 degrees.
    on_its_side: bool,
    subpixel: Option<wl_output::Subpixel>,
    refresh_interval: Option<Duration>,
}

impl InProgressOutput {
    /// Records a property of the output. Returns the output when `done` ends an update.
    fn handle_event(&mut self, event: wl_output::Event) -> Option<Output> {
        match event {
            wl_output::Event::Name { name } => {
                self.name = Some(name);
            }
            wl_output::Event::Scale { factor } => {
                self.scale = Some(factor);
            }
            wl_output::Event::Geometry {
                x,
                y,
                subpixel,
                transform,
                ..
            } => {
                self.position = Some(point(px(x as f32), px(y as f32)));
                self.on_its_side = matches!(
                    transform,
                    WEnum::Value(
                        wl_output::Transform::_90
                            | wl_output::Transform::_270
                            | wl_output::Transform::Flipped90
                            | wl_output::Transform::Flipped270
                    )
                );
                if let WEnum::Value(subpixel) = subpixel {
                    self.subpixel = Some(subpixel);
                }
            }
            wl_output::Event::Mode {
                flags,
                width,
                height,
                refresh,
            } => {
                // Compositors before wl_output v4 may also list modes the
                // output isn't using.
                if let WEnum::Value(flags) = flags
                    && flags.contains(wl_output::Mode::Current)
                {
                    self.size = Some(size(DevicePixels(width), DevicePixels(height)));
                    self.refresh_interval = refresh_interval_from_millihertz(refresh);
                }
            }
            wl_output::Event::Done => return self.complete(),
            _ => {}
        }
        None
    }

    fn complete(&self) -> Option<Output> {
        if let Some((position, mode_size)) = self.position.zip(self.size) {
            let scale = self.scale.unwrap_or(1);
            // The mode is in the panel's own orientation, before the output transform.
            let size = if self.on_its_side {
                size(mode_size.height, mode_size.width)
            } else {
                mode_size
            };
            // In its physical layout mode, Mutter gives the logical size in physical pixels,
            // also for a scaled output.
            let logical_size = self
                .logical_size
                .filter(|logical_size| *logical_size != size.to_pixels(1.0));
            Some(Output {
                name: self.name.clone(),
                scale,
                // Compositors based on wlroots place every `wl_output` at (0, 0).
                position: self.logical_position.unwrap_or(position),
                size,
                logical_size,
                subpixel: self.subpixel,
                refresh_interval: self.refresh_interval,
            })
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Output {
    pub(super) name: Option<String>,
    pub(super) scale: i32,
    /// In the compositor's logical coordinates, which the scale does not apply to.
    position: Point<Pixels>,
    size: Size<DevicePixels>,
    /// The size in the compositor's logical coordinates, when it tells it.
    logical_size: Option<Size<Pixels>>,
    pub(super) subpixel: Option<wl_output::Subpixel>,
    pub(super) refresh_interval: Option<Duration>,
}

impl Output {
    pub(super) fn bounds(&self, scale: f32) -> Bounds<Pixels> {
        // `wl_output` rounds a fractional scale up, so dividing by it makes the output too small.
        let size = self
            .logical_size
            .unwrap_or_else(|| self.size.to_pixels(scale));
        Bounds::new(self.position, size)
    }
}

pub(crate) struct WaylandClientState {
    serial_tracker: SerialTracker,
    globals: Globals,
    renderer_context: RendererContext,
    pub(super) compositor_gpu: Option<CompositorGpuHint>,
    wl_seat: wl_seat::WlSeat, // TODO: Multi seat support
    // Registry global name of `wl_seat`, until the compositor removes it.
    wl_seat_global: Option<u32>,
    tablets: tablet::Tablets,
    wl_pointer: Option<wl_pointer::WlPointer>,
    hold_gesture: Option<zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1>,
    pinch_gesture: Option<zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1>,
    pinch_scale: f32,
    pinch_target: Option<(ObjectId, Point<Pixels>)>,
    wl_keyboard: Option<wl_keyboard::WlKeyboard>,
    wl_touch: Option<wl_touch::WlTouch>,
    /// The fingers on the touchscreen, with the surface each one landed on.
    touches: Touches<ObjectId>,
    cursor_shape_device: Option<wp_cursor_shape_device_v1::WpCursorShapeDeviceV1>,
    data_device: Option<wl_data_device::WlDataDevice>,
    primary_selection: Option<zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1>,
    text_input: Option<zwp_text_input_v3::ZwpTextInputV3>,
    pre_edit_text: Option<String>,
    /// Where the compose sequence waits for its next key.
    compose_field: Option<ComposeField>,
    /// The name that each pressed key had, which its release has too.
    pressed_keys: FxHashMap<Keycode, String>,
    ime_pending: PendingIme,
    ime_commits: u32,
    ime_session: u32,
    ime_surrounding: Option<(String, usize, usize)>,
    composing: bool,
    /// What the input method was last told about the focused field.
    ime_content_hint: ContentHint,
    /// The surface with the text input focus, which moves after the keyboard focus.
    ime_surface: Option<ObjectId>,
    last_ime_cursor_rectangle: Option<ImeCursorRectangle>,
    // Surface to Window mapping
    windows: FxHashMap<ObjectId, WaylandWindowStatePtr>,
    gpu_recovery: crate::linux::gpu_recovery::GpuRecovery,
    // Output to scale mapping
    outputs: FxHashMap<ObjectId, Output>,
    // Kept after each `done`, since outputs only resend the properties that
    // changed before the next one.
    in_progress_outputs: FxHashMap<ObjectId, InProgressOutput>,
    wl_outputs: FxHashMap<ObjectId, wl_output::WlOutput>,
    // Registry global names of the outputs, for `global_remove`.
    output_globals: FxHashMap<u32, ObjectId>,
    keyboard_layout: LinuxKeyboardLayout,
    keymap_state: Option<xkb::State>,
    compose_state: Option<xkb::compose::State>,
    compose_loader: Option<ComposeLoader>,
    drag: DragState,
    drop_target: Option<ObjectId>,
    external_drag: Option<ExternalDrag>,
    click: ClickState,
    repeat: KeyRepeat,
    pub(super) modifiers: Modifiers,
    pub(super) capslock: Capslock,
    /// What is scrolling in the current pointer frame, when the compositor says so.
    axis_source: Option<AxisSource>,
    mouse_location: Option<Point<Pixels>>,
    /// Whether the focused window has yet to hear that the pointer moved to `mouse_location`.
    mouse_move_pending: bool,
    /// The windows whose frame callbacks fired in the events that are being handled, and when.
    due_frames: Vec<(ObjectId, Option<Instant>)>,
    continuous_scroll_delta: Option<Point<Pixels>>,
    discrete_scroll_delta: Option<Point<f32>>,
    vertical_modifier: f32,
    horizontal_modifier: f32,
    axis_stopped: bool,
    /// The surface that fingers on a touchpad are scrolling.
    finger_scroll: FingerScroll<ObjectId>,
    enter_token: Option<()>,
    mouse_focused_window: Option<WaylandWindowStatePtr>,
    keyboard_focused_window: Option<WaylandWindowStatePtr>,
    window_order: Vec<ObjectId>,
    loop_handle: LoopHandle<'static, ()>,
    cursor_style: Option<CursorStyle>,
    cursor_hidden_window: Option<WaylandWindowStatePtr>,
    // A cursor shown again can be the default arrow even without a cursor_style.
    raster_cursor: Option<(CursorStyle, i32)>,
    clipboard: Clipboard,
    data_offers: Vec<DataOffer<WlDataOffer>>,
    primary_data_offer: Option<DataOffer<ZwpPrimarySelectionOfferV1>>,
    cursor: Cursor,
    startup_activation_token: Option<String>,
    /// The environment this connection was made in, without its activation token.
    graphical_environment: GraphicalEnvironment,
    /// Long-lived sources this client registered on the loop, removed when it drops.
    registrations: Vec<RegistrationToken>,
    common: Rc<RefCell<LinuxCommon>>,
    ime_enabled: Option<bool>,
}

impl WaylandClientState {
    pub(super) fn register_window(&mut self, surface_id: ObjectId, window: WaylandWindowStatePtr) {
        self.windows.insert(surface_id.clone(), window);
        self.raise_window(&surface_id);
    }

    fn raise_window(&mut self, surface_id: &ObjectId) {
        if !self.windows.contains_key(surface_id) {
            return;
        }
        self.window_order.retain(|id| id != surface_id);
        self.window_order.insert(0, surface_id.clone());
    }

    fn raise_focused_window(&mut self, window: &WaylandWindowStatePtr) {
        let surface_id = window.surface().id();
        let root = outside_popups(window.clone(), WaylandWindowStatePtr::popup_parent);
        let root_id = root.surface().id();
        if root_id != surface_id {
            self.raise_window(&root_id);
        }
        self.raise_window(&surface_id);
    }

    /// The windows that the user can see, the last focused one first.
    fn windows_from_top(&self) -> impl Iterator<Item = &WaylandWindowStatePtr> {
        self.window_order
            .iter()
            .filter_map(|id| self.windows.get(id))
            .filter(|window| !window.is_dismissed() && !window.is_hidden())
    }

    fn topmost_toplevel(&self) -> Option<WaylandWindowStatePtr> {
        self.windows_from_top()
            .find(|window| window.toplevel().is_some())
            .cloned()
    }

    fn activation_target(&self) -> Option<WaylandWindowStatePtr> {
        if let Some(drop_target) = self.drop_target.as_ref() {
            let target = self
                .windows
                .get(drop_target)
                .filter(|window| !window.is_dismissed())
                .cloned()
                .and_then(|window| {
                    portal_parent(window, WaylandWindowStatePtr::popup_parent, |window| {
                        !window.is_dismissed() && window.toplevel().is_some()
                    })
                })?;
            let already_focused = self
                .keyboard_focused_window
                .as_ref()
                .is_some_and(|focused| {
                    outside_popups(focused.clone(), WaylandWindowStatePtr::popup_parent)
                        .ptr_eq(&target)
                });
            return (!already_focused).then_some(target);
        }
        if self.keyboard_focused_window.is_some() {
            return None;
        }
        self.topmost_toplevel()
    }

    fn portal_parent_window(&self) -> Option<WaylandWindowStatePtr> {
        if let Some(focused) = self.keyboard_focused_window.clone() {
            portal_parent(focused, WaylandWindowStatePtr::popup_parent, |window| {
                !window.is_dismissed() && window.toplevel().is_some()
            })
        } else {
            self.topmost_toplevel()
        }
    }

    fn take_keyboard_focus(&mut self) -> Option<WaylandWindowStatePtr> {
        self.enter_token = None;
        // После потери фокуса клиент больше не получает отпускания клавиш.
        self.repeat.current_id += 1;
        self.repeat.composed = None;
        self.modifiers = Modifiers::default();
        self.restore_cursor_after_hide();
        if let Some(compose) = &mut self.compose_state {
            compose.reset();
        }
        self.pre_edit_text = None;
        self.keyboard_focused_window.take()
    }

    /// Where the pointer is in `window`, if it is over that window.
    pub(super) fn mouse_position_in(
        &self,
        window: &WaylandWindowStatePtr,
    ) -> Option<Point<Pixels>> {
        self.mouse_focused_window
            .as_ref()
            .filter(|focused| focused.ptr_eq(window))
            .and(self.mouse_location)
    }

    /// What the held key `keycode` types when it repeats.
    fn repeated_keystroke(&self, keycode: Keycode) -> Option<Keystroke> {
        // Сочетания клавиш берутся из текущей раскладки. Составной символ
        // остаётся в кеше для текстового повтора после отпускания модификатора.
        if let Some((composed, keystroke)) = &self.repeat.composed
            && *composed == keycode
            && self.modifiers.is_subset_of(&Modifiers::shift())
        {
            return Some(keystroke.clone());
        }
        let keymap_state = self.keymap_state.as_ref()?;
        Some(keystroke_from_xkb(keymap_state, self.modifiers, keycode))
    }

    /// Takes the distance scrolled in a pointer frame, once its events are in.
    fn take_scroll_delta(&mut self, axis_source: Option<AxisSource>) -> Option<ScrollDelta> {
        let discrete = self.discrete_scroll_delta.take();
        // Steps without a source come from a wheel too. Not every wheel frame has steps, but
        // when it does, they repeat the same distance.
        let from_wheel = matches!(axis_source, None | Some(AxisSource::Wheel));
        let continuous = self
            .continuous_scroll_delta
            .take()
            .filter(|_| discrete.is_none() || !from_wheel);
        continuous
            .map(ScrollDelta::Pixels)
            .or(discrete.map(ScrollDelta::Lines))
    }
}

/// Follows `window` out of the popups it is in. Closing a popup closes its children, so a
/// window opened while a menu has the keyboard belongs to the window below the menu.
fn outside_popups<W>(mut window: W, popup_parent: impl Fn(&W) -> Option<W>) -> W {
    while let Some(parent) = popup_parent(&window) {
        window = parent;
    }
    window
}

/// The window a portal dialog belongs to, if it has one. The portal takes the surface of an
/// `xdg_toplevel`, and the compositor disconnects an application that exports any other.
fn portal_parent<W>(
    focused: W,
    popup_parent: impl Fn(&W) -> Option<W>,
    is_toplevel: impl Fn(&W) -> bool,
) -> Option<W> {
    Some(outside_popups(focused, popup_parent)).filter(is_toplevel)
}

/// Double-buffered text-input state, applied by the next `done`.
#[derive(Debug, Default, PartialEq)]
struct PendingIme {
    preedit: Option<(String, Option<Range<usize>>)>,
    commit: Option<String>,
    delete: Option<(usize, usize)>,
}

/// Whether a `done` answers a commit made before the current session was enabled.
fn is_stale_ime_event(serial: u32, session: u32) -> bool {
    (serial.wrapping_sub(session) as i32) < 0
}

struct DragState<DataOffer = wl_data_offer::WlDataOffer, Window = WaylandWindowStatePtr> {
    phase: DragPhase<DataOffer, Window>,
    position: Point<Pixels>,
    previous_drop: Option<Shared<oneshot::Receiver<()>>>,
}

// Чтение принадлежит конкретному Enter. После Drop оно может пережить
// Leave и следующий Enter, не забирая позицию нового переноса.
#[derive(Default)]
struct DragRead {
    dropped_at: std::cell::Cell<Option<Point<Pixels>>>,
    delivered: std::cell::Cell<Option<oneshot::Sender<()>>>,
}

enum DragPhase<DataOffer, Window> {
    Idle,
    Reading(Rc<DragRead>),
    Entered {
        data_offer: DataOffer,
        window: Window,
        /// The mime types to read after the drop, unless files are dragged.
        content: DragContent<String>,
    },
}

/// How long a source can take to send all of the dropped content. Dropped files wait for it.
const CONTENT_READ_TIME: Duration = Duration::from_secs(60);

/// The same for a file, which can be far larger.
const FILE_READ_TIME: Duration = Duration::from_secs(10 * 60);

/// Content that was dropped on a window and has to be read.
struct ContentDrop<DataOffer = wl_data_offer::WlDataOffer, Window = WaylandWindowStatePtr> {
    data_offer: DataOffer,
    window: Window,
    position: Point<Pixels>,
    content: DragContent<String>,
}

/// What becomes of a drag whose URI list has no files.
enum ContentDrag<DataOffer, Window> {
    Entered(Window, FileDropEvent),
    Dropped(ContentDrop<DataOffer, Window>),
}

trait FileDragDataOffer {
    fn finish(&self);
    fn destroy(&self);
}

struct DragFiles<DataOffer> {
    position: Point<Pixels>,
    paths: gpui::ExternalPaths,
    dropped_offer: Option<DataOffer>,
}

impl<DataOffer: FileDragDataOffer> DragFiles<DataOffer> {
    fn dispatch(self, mut send: impl FnMut(FileDropEvent) -> bool) {
        let position = self.position;
        let entered = send(FileDropEvent::Entered {
            position,
            paths: self.paths,
        });
        if let Some(offer) = self.dropped_offer {
            // Обработчик Entered может закрыть окно до отправки Submit.
            if entered && send(FileDropEvent::Submit { position }) {
                offer.finish();
            }
            offer.destroy();
        }
    }
}

impl FileDragDataOffer for wl_data_offer::WlDataOffer {
    fn finish(&self) {
        wl_data_offer::WlDataOffer::finish(self);
    }

    fn destroy(&self) {
        wl_data_offer::WlDataOffer::destroy(self);
    }
}

impl<DataOffer, Window> DragState<DataOffer, Window>
where
    DataOffer: FileDragDataOffer,
    Window: Clone,
{
    fn begin_uri_read(&mut self, position: Point<Pixels>) -> Rc<DragRead> {
        self.position = position;
        let read = Rc::new(DragRead::default());
        self.phase = DragPhase::Reading(read.clone());
        read
    }

    fn is_current(&self, read: &Rc<DragRead>) -> bool {
        matches!(&self.phase, DragPhase::Reading(active) if Rc::ptr_eq(active, read))
    }

    fn handle_motion(&mut self, position: Point<Pixels>) -> Option<(Window, PlatformInput)> {
        self.position = position;
        let DragPhase::Entered { window, .. } = &self.phase else {
            return None;
        };
        Some((
            window.clone(),
            PlatformInput::FileDrop(FileDropEvent::Pending { position }),
        ))
    }

    fn handle_leave(&mut self) -> Option<(Window, PlatformInput)> {
        let DragPhase::Entered {
            data_offer, window, ..
        } = std::mem::replace(&mut self.phase, DragPhase::Idle)
        else {
            return None;
        };
        data_offer.destroy();
        Some((window, PlatformInput::FileDrop(FileDropEvent::Exited)))
    }

    fn handle_drop(&mut self) -> Option<(Window, PlatformInput)> {
        match std::mem::replace(&mut self.phase, DragPhase::Idle) {
            DragPhase::Idle => None,
            DragPhase::Reading(read) => {
                let (delivered, wait) = oneshot::channel();
                read.dropped_at.set(Some(self.position));
                read.delivered.set(Some(delivered));
                self.previous_drop = Some(wait.shared());
                None
            }
            DragPhase::Entered {
                data_offer, window, ..
            } => {
                data_offer.finish();
                data_offer.destroy();
                Some((
                    window,
                    PlatformInput::FileDrop(FileDropEvent::Submit {
                        position: self.position,
                    }),
                ))
            }
        }
    }

    fn enter_content(
        &mut self,
        data_offer: DataOffer,
        window: Window,
        content: DragContent<String>,
    ) -> (Window, FileDropEvent) {
        let event = content.enter_event(self.position);
        self.phase = DragPhase::Entered {
            data_offer,
            window: window.clone(),
            content,
        };
        (window, event)
    }

    /// Continues a drag with its content, because its URI list had no files.
    fn enter_content_after_read(
        &mut self,
        read: &Rc<DragRead>,
        data_offer: DataOffer,
        window: Window,
        content: DragContent<String>,
    ) -> Option<ContentDrag<DataOffer, Window>> {
        if let Some(position) = read.dropped_at.take() {
            return Some(ContentDrag::Dropped(ContentDrop {
                data_offer,
                window,
                position,
                content,
            }));
        }
        if !self.is_current(read) {
            data_offer.destroy();
            return None;
        }
        let (window, event) = self.enter_content(data_offer, window, content);
        Some(ContentDrag::Entered(window, event))
    }

    /// Takes a drop of content. Files wait until the returned sender has announced it.
    fn take_dropped_content(
        &mut self,
    ) -> Option<(ContentDrop<DataOffer, Window>, oneshot::Sender<()>)> {
        let phase = std::mem::replace(&mut self.phase, DragPhase::Idle);
        let DragPhase::Entered {
            data_offer,
            window,
            content,
        } = phase
        else {
            self.phase = phase;
            return None;
        };
        if content.is_empty() {
            self.phase = DragPhase::Entered {
                data_offer,
                window,
                content,
            };
            return None;
        }
        let (delivered, wait) = oneshot::channel();
        self.previous_drop = Some(wait.shared());
        let position = self.position;
        let dropped = ContentDrop {
            data_offer,
            window,
            position,
            content,
        };
        Some((dropped, delivered))
    }

    fn complete_uri_read(
        &mut self,
        read: &Rc<DragRead>,
        data_offer: DataOffer,
        window: Window,
        paths: Option<gpui::ExternalPaths>,
    ) -> Option<(Window, DragFiles<DataOffer>)> {
        let Some(paths) = paths else {
            if self.is_current(read) {
                self.phase = DragPhase::Idle;
            }
            data_offer.destroy();
            return None;
        };
        let (position, dropped_offer) = if let Some(position) = read.dropped_at.take() {
            (position, Some(data_offer))
        } else if self.is_current(read) {
            self.phase = DragPhase::Entered {
                data_offer,
                window: window.clone(),
                content: DragContent::default(),
            };
            (self.position, None)
        } else {
            data_offer.destroy();
            return None;
        };
        Some((
            window,
            DragFiles {
                position,
                paths,
                dropped_offer,
            },
        ))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DataSourceKind {
    Clipboard,
    /// A drag out of a window, with what it offers.
    Drag(DragOffer),
}

pub(crate) struct ExternalDrag {
    icon: Option<super::cpu_surface::DragIcon>,
    source: wl_data_source::WlDataSource,
    window: WaylandWindowStatePtr,
    is_text: bool,
    /// Whether the pointer has left the window since, as it does when the compositor takes it for
    /// the drag.
    pointer_left: bool,
}

pub(crate) struct KeyRepeat {
    interval: Option<Duration>,
    delay: Duration,
    current_id: u64,
    current_keycode: Option<xkb::Keycode>,
    /// The held key that started, continued or finished a compose sequence. Its code alone doesn't
    /// tell what it typed.
    composed: Option<(Keycode, Keystroke)>,
}

impl KeyRepeat {
    fn start(&mut self, keycode: Keycode, keymap_state: &xkb::State) -> Option<u64> {
        self.interval?;
        if !keymap_state.get_keymap().key_repeats(keycode) {
            self.current_keycode = None;
            return None;
        }
        self.current_id += 1;
        self.current_keycode = Some(keycode);
        Some(self.current_id)
    }

    fn interval_for(&self, id: u64) -> Option<Duration> {
        self.interval
            .filter(|_| id == self.current_id && self.current_keycode.is_some())
    }
}

pub(crate) enum PendingActivation {
    /// URI to open in the web browser.
    Uri(String),
    /// Path to open in the file explorer.
    Path(PathBuf),
    /// A program that starts when it has the token.
    Program(futures::channel::mpsc::UnboundedSender<String>),
    /// A window from ourselves to raise.
    Window(ObjectId),
}

impl WaylandClientState {
    fn consume_startup_activation_token(&mut self, surface: &wl_surface::WlSurface) {
        let Some(startup_activation_token) = self.startup_activation_token.take() else {
            return;
        };
        let Some(activation) = self.globals.activation.as_ref() else {
            return;
        };
        activation.activate(startup_activation_token, surface);
    }
}

/// This struct is required to conform to Rust's orphan rules, so we can dispatch on the state but hand the
/// window to GPUI.
#[derive(Clone)]
pub(crate) struct WaylandClientStatePtr(Weak<RefCell<WaylandClientState>>);

/// Tells the focused window that the keyboard left it.
fn end_keyboard_focus(mut state: RefMut<WaylandClientState>) {
    let (modifiers, capslock) = (state.modifiers, state.capslock);
    let Some(window) = state.take_keyboard_focus() else {
        return;
    };
    drop(state);
    window.handle_ime(ImeInput::DeleteText);
    window.set_focused(false);
    // The releases go to another window. A window behind a dialog may have missed one before. An
    // app can close the window as soon as it is inactive.
    if (modifiers != Modifiers::default() || window.is_blocked()) && window.surface().is_alive() {
        window.handle_input(PlatformInput::ModifiersChanged(ModifiersChangedEvent {
            modifiers: Modifiers::default(),
            capslock,
        }));
    }
}

impl WaylandClientStatePtr {
    pub(super) fn get_client(&self) -> Rc<RefCell<WaylandClientState>> {
        self.0
            .upgrade()
            .expect("The pointer should always be valid when dispatching in wayland")
    }

    pub(super) fn schedule_gpu_recovery(&self) {
        if let Some(client) = self.0.upgrade() {
            self.arm_gpu_recovery(&client.borrow());
        }
    }

    fn arm_gpu_recovery(&self, state: &WaylandClientState) {
        state.gpu_recovery.schedule(
            &state.loop_handle,
            self.0.clone(),
            |client| client.windows.values().cloned().collect(),
            WaylandWindowStatePtr::wake_gpu_recovery,
        );
    }

    /// Reports that the outputs may have changed. The client state and
    /// `LinuxCommon` must not be borrowed, since GPUI reads the displays while
    /// handling it.
    fn report_displays_changed(&self) {
        self.get_client().borrow_mut().refresh_cursor_scale();
        let common = self.get_client().borrow().common.clone();
        let callbacks = common.borrow().callbacks.clone();
        callbacks.displays_changed.with(|callback| callback());
    }

    fn set_double_click_interval(&self, interval: Duration) {
        if let Some(client) = self.0.upgrade() {
            client.borrow_mut().click.set_limits(Some(interval), None);
        }
    }

    fn set_appearance(&self, appearance: WindowAppearance) {
        if let Some(client) = self.0.upgrade() {
            // Observers run inside the callback and can use the client.
            client.borrow().common.borrow_mut().appearance = appearance;
            apply_appearance(&client);
        }
    }

    /// Returns the client, or `None` if it was dropped, for example by a switch to headless mode.
    pub(super) fn try_get_client(&self) -> Option<Rc<RefCell<WaylandClientState>>> {
        self.0.upgrade()
    }

    /// The only output, when exactly one is connected.
    pub(super) fn sole_output(&self) -> Option<(ObjectId, Output)> {
        let client = self.try_get_client()?;
        let state = client.try_borrow().ok()?;
        let mut outputs = state.outputs.iter();
        let (id, output) = outputs.next()?;
        if outputs.next().is_some() {
            return None;
        }
        Some((id.clone(), output.clone()))
    }

    fn dispatch_scheduled_frames(&self) {
        let Some(client) = self.0.upgrade() else {
            return;
        };
        // Release the client borrow before ticking: the tick re-enters GPUI, which can
        // borrow the client again (e.g. IME updates).
        let windows = client
            .borrow()
            .windows
            .values()
            .cloned()
            .collect::<Vec<WaylandWindowStatePtr>>();
        for window in windows {
            window.scheduled_frame_fired();
        }
    }

    /// Draws the frames whose callbacks fired. A new size can come together with the callback, and
    /// a frame of the old size would make Sway send that size again, back and forth without end.
    fn draw_due_frames(&self) {
        let Some(client) = self.0.upgrade() else {
            return;
        };
        let due_frames = mem::take(&mut client.borrow_mut().due_frames);
        for (surface_id, signal_at) in due_frames {
            let window = get_window(&mut client.borrow_mut(), &surface_id);
            if let Some(window) = window {
                window.frame_callback_fired(signal_at);
            }
        }
    }

    /// Queue a retry tick for `surface_id` one refresh interval from now. An immediate
    /// retry would spin against the frame-rate throttle that deferred the draw in the
    /// first place.
    pub(super) fn schedule_frame_retry(&self, surface_id: &ObjectId) {
        let client = self.get_client();
        let state = client.borrow();
        let surface_id = surface_id.clone();
        let this = self.clone();
        if let Err(err) = state.loop_handle.insert_source(
            Timer::from_duration(FRAME_RETRY_INTERVAL),
            move |deadline, _, _| {
                let Some(client) = this.0.upgrade() else {
                    return TimeoutAction::Drop;
                };
                let window = get_window(&mut client.borrow_mut(), &surface_id);
                if let Some(window) = window {
                    window.retry_timer_fired(deadline);
                }
                TimeoutAction::Drop
            },
        ) {
            log::error!("Failed to schedule frame retry: {err}");
        }
    }

    pub(super) fn get_serial(&self, kind: SerialKind) -> Serial {
        self.0.upgrade().unwrap().borrow().serial_tracker.get(kind)
    }

    /// The seat that the user's input comes from. The compositor can replace it.
    pub(super) fn seat(&self) -> wl_seat::WlSeat {
        self.get_client().borrow().wl_seat.clone()
    }

    pub(super) fn take_activation_token(&self) -> Option<String> {
        let client = self.get_client();
        let state = client.borrow();
        let common = state.common.borrow();
        common.system_notifications.take_activation_token()
    }

    pub(super) fn activation_context(&self) -> Option<ActivationContext> {
        self.0
            .upgrade()?
            .borrow()
            .serial_tracker
            .activation_context()
    }

    pub(super) fn move_press(&self, closed: &wl_surface::WlSurface, below: wl_surface::WlSurface) {
        let client = self.get_client();
        client.borrow_mut().serial_tracker.move_press(closed, below);
    }

    pub(super) fn start_external_drag(
        &self,
        surface: &wl_surface::WlSurface,
        payload: &ExternalDragPayload,
    ) -> bool {
        let client = self.get_client();
        let mut state = client.borrow_mut();

        let Some(window) = get_window(&mut state, &surface.id()) else {
            return false;
        };

        let (Some(data_device_manager), Some(data_device)) = (
            state.globals.data_device_manager.as_ref(),
            state.data_device.as_ref(),
        ) else {
            return false;
        };

        let offer = external_drag_offer(payload);
        if offer.is_empty() {
            return false;
        }

        let serial = state.serial_tracker.get(SerialKind::MousePress);
        let source = data_device_manager
            .create_data_source(&state.globals.qh, DataSourceKind::Drag(offer.clone()));
        for (mime_type, _) in offer.iter() {
            source.offer(mime_type.clone());
        }
        // File managers can choose a move within a disk, which takes the file away from the app.
        source.set_actions(DndAction::Copy);
        let icon = payload.picture().and_then(|picture| {
            super::cpu_surface::DragIcon::new(&state.globals, picture, window.surface_scale())
        });
        data_device.start_drag(
            Some(&source),
            surface,
            icon.as_ref().map(|icon| &icon.surface),
            serial.as_raw(),
        );
        if let Some(icon) = &icon {
            icon.surface.commit();
        }

        state.external_drag = Some(ExternalDrag {
            icon,
            source,
            window,
            is_text: matches!(payload, ExternalDragPayload::Text(_)),
            pointer_left: false,
        });
        true
    }

    pub(super) fn enable_ime(&self) {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        state.ime_enabled = Some(true);
        state.last_ime_cursor_rectangle = None;
        let Some(text_input) = state.text_input.take() else {
            return;
        };

        text_input.enable();
        state.ime_pending = PendingIme::default();
        let mut content_hint = ContentHint::None;
        let mut cursor_rectangle = None;
        let mut surrounding = None;
        if let Some(window) = state.keyboard_focused_window.clone() {
            drop(state);
            content_hint = window.content_hint();
            if let Some(area) = window.get_ime_area() {
                let area = ImeCursorRectangle::from(area);
                set_ime_cursor_rectangle(&text_input, area);
                cursor_rectangle = Some(area);
            }
            surrounding = window.surrounding_text();
            if let Some((text, cursor, anchor)) = &surrounding {
                text_input.set_surrounding_text(text.clone(), *cursor as i32, *anchor as i32);
            }
            state = client.borrow_mut();
        }
        if state.ime_enabled != Some(true) {
            text_input.disable();
            text_input.commit();
            state.ime_commits = state.ime_commits.wrapping_add(1);
            state.ime_session = state.ime_commits;
            state.text_input = Some(text_input);
            return;
        }
        text_input.set_content_type(content_hint, ContentPurpose::Normal);
        state.ime_content_hint = content_hint;
        text_input.commit();
        state.ime_commits = state.ime_commits.wrapping_add(1);
        state.ime_session = state.ime_commits;
        state.ime_surrounding = surrounding;
        state.last_ime_cursor_rectangle = cursor_rectangle;
        state.text_input = Some(text_input);
    }

    pub(super) fn disable_ime(&self) {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        state.ime_enabled = Some(false);
        state.composing = false;
        state.ime_pending = PendingIme::default();
        state.ime_surrounding = None;
        if let Some(text_input) = &state.text_input {
            text_input.disable();
            text_input.commit();
            state.ime_commits = state.ime_commits.wrapping_add(1);
            state.ime_session = state.ime_commits;
        }
    }

    pub(super) fn titlebar_double_click(&self) -> TitlebarDoubleClick {
        let client = self.get_client();
        let state = client.borrow();
        state.common.borrow().titlebar_double_click
    }

    /// Tells the input method what the focused field takes now.
    pub(super) fn update_content_type(&self) {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        if state.ime_enabled != Some(true) {
            return;
        }
        let (Some(text_input), Some(window)) = (
            state.text_input.clone(),
            state.keyboard_focused_window.clone(),
        ) else {
            return;
        };
        let content_hint = window.content_hint();
        if state.ime_content_hint != content_hint {
            text_input.set_content_type(content_hint, ContentPurpose::Normal);
            text_input.commit();
            state.ime_content_hint = content_hint;
            state.ime_commits = state.ime_commits.wrapping_add(1);
        }
    }

    /// Drops the composition of the compositor's input method. The protocol has
    /// no reset request, so the session is disabled and enabled again.
    pub(super) fn restart_ime(&self) {
        let enabled = self.ime_enabled() == Some(true);
        if enabled {
            self.disable_ime();
            self.enable_ime();
        }
    }

    pub(super) fn is_composing(&self) -> bool {
        self.get_client().borrow().composing
    }

    /// Sends the text around the caret when it changed since the last commit.
    pub(super) fn update_surrounding_text(&self, surrounding: Option<(String, usize, usize)>) {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        if state.ime_enabled != Some(true) || state.ime_surrounding == surrounding {
            return;
        }
        let Some(text_input) = state.text_input.clone() else {
            return;
        };
        let (text, cursor, anchor) = surrounding.clone().unwrap_or_default();
        text_input.set_surrounding_text(text, cursor as i32, anchor as i32);
        text_input.commit();
        state.ime_surrounding = surrounding;
        state.ime_commits = state.ime_commits.wrapping_add(1);
    }

    pub(super) fn ime_enabled(&self) -> Option<bool> {
        let client = self.get_client();
        client.borrow().ime_enabled
    }

    pub(super) fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        if state.pre_edit_text.is_some() {
            return;
        }
        let Some(text_input) = state.text_input.clone() else {
            return;
        };
        if state.ime_enabled != Some(true) {
            return;
        }
        if update_ime_cursor_rectangle(&text_input, &mut state.last_ime_cursor_rectangle, bounds) {
            state.ime_commits = state.ime_commits.wrapping_add(1);
        }
    }

    fn handle_keyboard_layout_change(&self) {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        let layout = match &state.keymap_state {
            Some(keymap_state) => LinuxKeyboardLayout::from_xkb(keymap_state),
            None => LinuxKeyboardLayout::new(UNKNOWN_KEYBOARD_LAYOUT_NAME),
        };
        if layout != state.keyboard_layout {
            state.keyboard_layout = layout;
            let callbacks = state.common.borrow().callbacks.clone();
            drop(state);
            callbacks.keyboard_layout_change.with(|callback| callback());
        }
    }

    /// Tells the focused window where the pointer is now. Many moves can queue up while a frame is
    /// drawn, so the last of them waits for the next event that is not a move.
    fn send_pending_mouse_move(&self) {
        let Some(client) = self.0.upgrade() else {
            return;
        };
        let mut state = client.borrow_mut();
        if !mem::take(&mut state.mouse_move_pending) {
            return;
        }
        if let Some((window, position)) =
            state.mouse_focused_window.clone().zip(state.mouse_location)
        {
            let input = PlatformInput::MouseMove(MouseMoveEvent {
                position,
                pressed_button: state.click.clicks.held.pressed_button(),
                modifiers: state.modifiers,
            });
            drop(state);
            window.handle_input(input);
        }
    }

    pub(super) fn drop_window(&self, surface_id: &ObjectId) {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        let closed_window = state.windows.remove(surface_id).unwrap();
        state.window_order.retain(|id| id != surface_id);
        if let Some(drag) = &mut state.external_drag
            && drag.window.ptr_eq(&closed_window)
        {
            drag.icon = None;
        }
        if state.drop_target.as_ref() == Some(surface_id) {
            state.drop_target = None;
        }
        if let Some(window) = state.mouse_focused_window.take()
            && !window.ptr_eq(&closed_window)
        {
            state.mouse_focused_window = Some(window);
        }
        if let Some(window) = state.keyboard_focused_window.take()
            && !window.ptr_eq(&closed_window)
        {
            state.keyboard_focused_window = Some(window);
        }
        if let Some(window) = state.cursor_hidden_window.take()
            && !window.ptr_eq(&closed_window)
        {
            state.cursor_hidden_window = Some(window);
        }
    }
}

impl WaylandClientState {
    fn replace_seat(
        &mut self,
        registry: &wl_registry::WlRegistry,
        name: u32,
        version: u32,
        qh: &QueueHandle<WaylandClientStatePtr>,
    ) {
        let Ok(version) = wl_seat_version(version) else {
            log::error!("ignoring wl_seat below the required version");
            return;
        };
        if let Some(drag) = &mut self.external_drag {
            drag.icon = None;
        }
        if let Some(data_device) = self.data_device.take() {
            data_device.release();
        }
        if let Some(primary_selection) = self.primary_selection.take() {
            primary_selection.destroy();
        }
        self.wl_seat.release();
        self.wl_seat = registry.bind::<wl_seat::WlSeat, _, _>(name, version, qh, ());
        self.tablets = tablet::Tablets::new(&self.globals, &self.wl_seat);
        self.wl_seat_global = Some(name);
        (self.data_device, self.primary_selection) =
            self.globals.get_selection_devices(&self.wl_seat);
    }

    fn hide_cursor_until_mouse_moves(&mut self) {
        if self.cursor_hidden_window.is_some() {
            return;
        }
        let Some(focused_window) = self.mouse_focused_window.clone() else {
            // No surface to apply the hidden cursor to.
            return;
        };
        let serial = self.serial_tracker.get(SerialKind::MouseEnter).as_raw();
        if let Some(tool) = &self.tablets.active {
            tool.set_cursor(serial, None, 0, 0);
        } else if let Some(pointer) = &self.wl_pointer {
            pointer.set_cursor(serial, None, 0, 0);
        } else {
            return;
        }
        self.cursor_hidden_window = Some(focused_window);
    }

    fn refresh_cursor_after_settings_change(&mut self) {
        if self.cursor_shape_device.is_some()
            || self.cursor_hidden_window.is_some()
            || (self.wl_pointer.is_none() && self.tablets.active.is_none())
        {
            return;
        }
        let Some(window) = &self.mouse_focused_window else {
            return;
        };
        let style = if window.is_blocked() {
            CursorStyle::Arrow
        } else {
            self.cursor_style.unwrap_or(CursorStyle::Arrow)
        };
        WaylandConnection::apply_cursor_style(self, style);
    }

    fn restore_cursor_after_hide(&mut self) {
        if self.cursor_hidden_window.take().is_none() {
            return;
        }
        let style = self.cursor_style.unwrap_or(CursorStyle::Arrow);
        if self.mouse_focused_window.is_none() {
            log::warn!(
                "wayland: no focused surface to restore cursor style {:?} after hide; cursor may stay invisible",
                style
            );
            return;
        };
        WaylandConnection::apply_cursor_style(self, style);
    }

    fn set_raster_cursor(
        &mut self,
        pointer: &wl_pointer::WlPointer,
        serial: u32,
        style: CursorStyle,
        scale: i32,
    ) {
        self.raster_cursor = Some((style, scale));
        self.cursor
            .set_icon(pointer, serial, cursor_style_to_icon_names(style), scale);
    }

    fn refresh_cursor_scale(&mut self) {
        if self.cursor_shape_device.is_some() || self.cursor_hidden_window.is_some() {
            return;
        }
        let (Some(window), Some((style, previous_scale))) =
            (self.mouse_focused_window.as_ref(), self.raster_cursor)
        else {
            return;
        };
        if window.is_blocked() && style != CursorStyle::Arrow {
            return;
        }
        let scale = window.primary_output_scale();
        if scale != previous_scale {
            WaylandConnection::apply_cursor_style(self, style);
        }
    }
}

/// A connection to the Wayland compositor.
///
/// Not `Clone`: dropping it tears down the connection and its event-loop sources.
pub(crate) struct WaylandConnection(Rc<RefCell<WaylandClientState>>);

fn activate_app(client: &RefCell<WaylandClientState>) {
    let target = client.borrow().activation_target();
    if let Some(window) = target {
        window.activate();
    }
}

fn apply_appearance(client: &RefCell<WaylandClientState>) {
    // Observers run inside the callback and can use the client.
    let (appearance, windows) = {
        let client = client.borrow();
        let appearance = client.common.borrow().window_appearance();
        (
            appearance,
            client.windows.values().cloned().collect::<Vec<_>>(),
        )
    };
    for mut window in windows {
        window.set_appearance(appearance);
    }
}

impl Drop for WaylandConnection {
    fn drop(&mut self) {
        let (loop_handle, registrations) = {
            let mut state = self.0.borrow_mut();
            (
                state.loop_handle.clone(),
                std::mem::take(&mut state.registrations),
            )
        };
        for token in registrations {
            loop_handle.remove(token);
        }

        let mut state = self.0.borrow_mut();
        state.common.borrow_mut().after_wake = None;
        state.windows.clear();

        if let Some(wl_pointer) = &state.wl_pointer {
            wl_pointer.release();
        }
        if let Some(cursor_shape_device) = &state.cursor_shape_device {
            cursor_shape_device.destroy();
        }
        if let Some(data_device) = &state.data_device {
            data_device.release();
        }
        if let Some(text_input) = &state.text_input {
            text_input.destroy();
        }
    }
}

const WL_DATA_DEVICE_MANAGER_VERSION: u32 = 3;

/// Returns the path of the socket that `WAYLAND_DISPLAY` names, as libwayland resolves it.
fn wayland_socket_path(environment: &GraphicalEnvironment) -> anyhow::Result<PathBuf> {
    let display = environment
        .wayland_display
        .as_ref()
        .filter(|display| !display.is_empty())
        .context("WAYLAND_DISPLAY is not set")?;
    let display = PathBuf::from(display);
    let socket_path = if display.is_absolute() {
        display
    } else {
        let runtime_directory = environment
            .xdg_runtime_dir
            .as_ref()
            .filter(|directory| !directory.is_empty())
            .context("XDG_RUNTIME_DIR is not set")?;
        PathBuf::from(runtime_directory).join(display)
    };
    Ok(socket_path)
}

fn wl_seat_version(version: u32) -> anyhow::Result<u32> {
    // We rely on the wl_pointer.frame event
    const WL_SEAT_MIN_VERSION: u32 = 5;
    // Mutter repeats held keys itself, and tells only clients of version 10 and later about
    // repeats of a key whose press an input method took.
    const WL_SEAT_MAX_VERSION: u32 = 10;

    if version < WL_SEAT_MIN_VERSION {
        anyhow::bail!(
            "wl_seat below required version: {} < {}",
            version,
            WL_SEAT_MIN_VERSION
        );
    }

    Ok(version.clamp(WL_SEAT_MIN_VERSION, WL_SEAT_MAX_VERSION))
}

fn wl_output_version(version: u32) -> anyhow::Result<u32> {
    const WL_OUTPUT_MIN_VERSION: u32 = 2;
    const WL_OUTPUT_MAX_VERSION: u32 = 4;

    if version < WL_OUTPUT_MIN_VERSION {
        anyhow::bail!(
            "wl_output below required version: {} < {}",
            version,
            WL_OUTPUT_MIN_VERSION
        );
    }

    Ok(version.clamp(WL_OUTPUT_MIN_VERSION, WL_OUTPUT_MAX_VERSION))
}

impl WaylandConnection {
    /// Connects to the Wayland compositor `environment` names, or through `inherited_socket` when
    /// given, and registers its event sources on `handle`.
    ///
    /// Dropping the connection removes its sources, leaving the loop and `common` usable without
    /// Wayland.
    pub(crate) fn attach(
        handle: LoopHandle<'static, ()>,
        common: Rc<RefCell<LinuxCommon>>,
        environment: &GraphicalEnvironment,
        inherited_socket: Option<UnixStream>,
        activation_token: Option<String>,
    ) -> anyhow::Result<Self> {
        let stream = match inherited_socket {
            Some(stream) => stream,
            None => {
                let socket_path = wayland_socket_path(environment)?;
                UnixStream::connect(&socket_path).with_context(|| {
                    format!(
                        "failed to connect to Wayland compositor at {}",
                        socket_path.display()
                    )
                })?
            }
        };
        let conn =
            Connection::from_socket(stream).context("failed to connect to Wayland compositor")?;
        let (globals, mut event_queue) = registry_queue_init::<WaylandClientStatePtr>(&conn)
            .context("failed to initialize Wayland registry")?;
        let qh = event_queue.handle();

        let mut seat: Option<(u32, wl_seat::WlSeat)> = None;
        #[allow(clippy::mutable_key_type)]
        let mut in_progress_outputs = FxHashMap::default();
        #[allow(clippy::mutable_key_type)]
        let mut wl_outputs: FxHashMap<ObjectId, wl_output::WlOutput> = FxHashMap::default();
        let mut output_globals: FxHashMap<u32, ObjectId> = FxHashMap::default();
        globals.contents().with_list(|list| -> anyhow::Result<()> {
            for global in list {
                match &global.interface[..] {
                    // Compositors announce the user's seat first. Others may belong to a tool
                    // that controls the desktop.
                    "wl_seat" if seat.is_none() => {
                        let wl_seat = globals.registry().bind::<wl_seat::WlSeat, _, _>(
                            global.name,
                            wl_seat_version(global.version)?,
                            &qh,
                            (),
                        );
                        seat = Some((global.name, wl_seat));
                    }
                    "wl_output" => {
                        let output = globals.registry().bind::<wl_output::WlOutput, _, _>(
                            global.name,
                            wl_output_version(global.version)?,
                            &qh,
                            (),
                        );
                        in_progress_outputs.insert(output.id(), InProgressOutput::default());
                        output_globals.insert(global.name, output.id());
                        wl_outputs.insert(output.id(), output);
                    }
                    _ => {}
                }
            }
            Ok(())
        })?;

        let compositor_gpu = detect_compositor_gpu(&conn, &globals);
        let gpu_context = Rc::new(RefCell::new(None));

        let (frame_ping, frame_ping_source) =
            calloop::ping::make_ping().context("failed to create Wayland frame ping")?;
        let (seat_global, seat) = seat.context("Wayland compositor does not provide wl_seat")?;
        let foreground_executor = common.borrow().foreground_executor.clone();
        let background_executor = foreground_executor.background_executor();
        let globals = Globals::new(globals, foreground_executor, qh.clone(), frame_ping)
            .context("failed to bind required Wayland globals")?;

        if let Some(manager) = &globals.xdg_output_manager {
            for (id, output) in &wl_outputs {
                if let Some(in_progress_output) = in_progress_outputs.get_mut(id) {
                    in_progress_output.xdg_output =
                        Some(manager.get_xdg_output(output, &qh, id.clone()));
                }
            }
        }

        let (data_device, primary_selection) = globals.get_selection_devices(&seat);

        let cursor = Cursor::new(&conn, &globals, 24);

        let state = Rc::new(RefCell::new(WaylandClientState {
            serial_tracker: SerialTracker::new(),
            tablets: tablet::Tablets::new(&globals, &seat),
            globals,
            renderer_context: RendererContext::new(gpu_context),
            compositor_gpu,
            wl_seat: seat,
            wl_seat_global: Some(seat_global),
            wl_pointer: None,
            wl_touch: None,
            touches: Touches::default(),
            wl_keyboard: None,
            hold_gesture: None,
            pinch_gesture: None,
            pinch_scale: 1.0,
            pinch_target: None,
            cursor_shape_device: None,
            data_device,
            primary_selection,
            text_input: None,
            pre_edit_text: None,
            compose_field: None,
            pressed_keys: Default::default(),
            ime_pending: PendingIme::default(),
            ime_commits: 0,
            ime_session: 0,
            ime_surrounding: None,
            composing: false,
            ime_content_hint: ContentHint::None,
            ime_surface: None,
            last_ime_cursor_rectangle: None,
            outputs: FxHashMap::default(),
            in_progress_outputs,
            output_globals,
            wl_outputs,
            windows: FxHashMap::default(),
            gpu_recovery: Default::default(),
            common,
            keyboard_layout: LinuxKeyboardLayout::new(UNKNOWN_KEYBOARD_LAYOUT_NAME),
            keymap_state: None,
            compose_state: None,
            compose_loader: None,
            drag: DragState {
                phase: DragPhase::Idle,
                position: Point::default(),
                previous_drop: None,
            },
            drop_target: None,
            external_drag: None,
            click: ClickState::default(),
            repeat: KeyRepeat {
                interval: Some(Duration::from_secs(1) / 16),
                delay: Duration::from_millis(500),
                current_id: 0,
                current_keycode: None,
                composed: None,
            },
            modifiers: Modifiers {
                shift: false,
                control: false,
                alt: false,
                function: false,
                platform: false,
            },
            capslock: Capslock { on: false },
            axis_stopped: false,
            finger_scroll: FingerScroll::new(),
            axis_source: None,
            mouse_location: None,
            mouse_move_pending: false,
            due_frames: Vec::new(),
            continuous_scroll_delta: None,
            discrete_scroll_delta: None,
            vertical_modifier: -1.0,
            horizontal_modifier: -1.0,
            mouse_focused_window: None,
            keyboard_focused_window: None,
            window_order: Vec::new(),
            loop_handle: handle.clone(),
            enter_token: None,
            cursor_style: None,
            cursor_hidden_window: None,
            raster_cursor: None,
            clipboard: Clipboard::new(conn.clone(), handle.clone()),
            data_offers: Vec::new(),
            primary_data_offer: None,
            cursor,
            startup_activation_token: activation_token,
            graphical_environment: GraphicalEnvironment {
                activation_token: None,
                ..environment.clone()
            },
            registrations: Vec::new(),
            ime_enabled: None,
        }));

        // From here on, `Drop` removes whatever was registered if a later step fails.
        let client = Self(state);
        let pointer = WaylandClientStatePtr(Rc::downgrade(&client.0));

        client.0.borrow().common.borrow_mut().after_wake = Some(Rc::new({
            let client = pointer.clone();
            move || {
                if let Some(client) = client.0.upgrade() {
                    for window in client.borrow().windows.values() {
                        window.upload_again();
                    }
                }
            }
        }));

        client.register_source(
            handle.insert_source(frame_ping_source, {
                let client = pointer.clone();
                move |_, _, _| client.dispatch_scheduled_frames()
            }),
            "failed to register Wayland frame source",
        )?;

        client.register_source(
            handle.insert_source(XDPEventSource::new(&background_executor), {
                let client = pointer.clone();
                move |event, _, _| match event {
                    XDPEvent::WindowAppearance(appearance) => {
                        client.set_appearance(appearance);
                    }
                    XDPEvent::DoubleClickInterval(interval) => {
                        client.set_double_click_interval(interval);
                    }
                    XDPEvent::TitlebarDoubleClick(action) => {
                        if let Some(client) = client.0.upgrade() {
                            client.borrow().common.borrow_mut().titlebar_double_click =
                                TitlebarDoubleClick::parse(&action);
                        }
                    }
                    XDPEvent::ButtonLayout(layout_str) => {
                        if let Some(client) = client.0.upgrade() {
                            let layout = WindowButtonLayout::parse(&layout_str)
                                .log_err()
                                .unwrap_or_else(WindowButtonLayout::linux_default);
                            // Observers run inside the callback and can use the client.
                            let windows = {
                                let client = client.borrow();
                                client.common.borrow_mut().button_layout = layout;
                                client.windows.values().cloned().collect::<Vec<_>>()
                            };
                            for window in windows {
                                window.set_button_layout();
                            }
                        }
                    }
                    XDPEvent::CursorTheme(theme) => {
                        if let Some(client) = client.0.upgrade() {
                            let mut client = client.borrow_mut();
                            client.cursor.set_theme(theme);
                            client.refresh_cursor_after_settings_change();
                        }
                    }
                    XDPEvent::CursorSize(size) => {
                        if let Some(client) = client.0.upgrade() {
                            let mut client = client.borrow_mut();
                            client.cursor.set_size(size);
                            client.refresh_cursor_after_settings_change();
                        }
                    }
                    XDPEvent::TextRenderingMode(mode) => {
                        if let Some(client) = client.0.upgrade() {
                            let client = client.borrow();
                            if client
                                .common
                                .borrow()
                                .text_system
                                .set_system_rendering_mode(mode)
                            {
                                for window in client.windows.values() {
                                    window.request_redraw();
                                }
                            }
                        }
                    }
                    XDPEvent::TextScaleFactor(scale) => {
                        if let Some(client) = client.0.upgrade() {
                            let common = client.borrow().common.clone();
                            let previous =
                                mem::replace(&mut common.borrow_mut().text_scale_factor, scale);
                            if previous != scale {
                                let callbacks = common.borrow().callbacks.clone();
                                let slot = &callbacks.text_scale_factor_change;
                                slot.with(|callback| callback());
                            }
                        }
                    }
                }
            }),
            "failed to register desktop portal source",
        )?;

        // Receive the outputs' descriptions now, so displays are known before
        // the app's first windows open.
        let mut pointer = pointer;
        event_queue
            .roundtrip(&mut pointer)
            .context("failed to receive initial Wayland state")
            .log_err();

        let backend = conn.backend();
        client.register_source(
            handle.insert_source(WaylandSource::new(conn, event_queue), {
                let mut client = pointer;
                move |_, queue, _| {
                    let dispatched = queue.dispatch_pending(&mut client);
                    client.send_pending_mouse_move();
                    client.draw_due_frames();
                    if matches!(dispatched, Ok(0)) {
                        // Libwayland before 1.23 gives up the connection when a request doesn't fit
                        // into the full socket. It calls that `WouldBlock`, on which
                        // `WaylandSource` only tries again, forever. This call returns that error
                        // for no other reason.
                        // https://github.com/zed-industries/gpui/issues/130
                        return Ok(backend.dispatch_inner_queue()?);
                    }
                    dispatched
                }
            }),
            "failed to register Wayland connection source",
        )?;

        Ok(client)
    }

    fn register_source<E: std::fmt::Display>(
        &self,
        result: Result<RegistrationToken, E>,
        description: &str,
    ) -> anyhow::Result<()> {
        let token = result.map_err(|error| anyhow::anyhow!("{description}: {error}"))?;
        self.0.borrow_mut().registrations.push(token);
        Ok(())
    }

    pub(crate) fn has_windows(&self) -> bool {
        !self.0.borrow().windows.is_empty()
    }

    pub(crate) fn graphical_environment(&self) -> GraphicalEnvironment {
        self.0.borrow().graphical_environment.clone()
    }
}

impl WaylandConnection {
    #[cfg(test)]
    pub(crate) fn decoration_test_surface(
        &self,
        handle: AnyWindowHandle,
    ) -> super::decoration_test_support::SurfaceProbe {
        let state = self.0.borrow();
        let surface = state
            .windows
            .values()
            .find(|window| window.handle().window_id() == handle.window_id())
            .and_then(WaylandWindowStatePtr::xdg_surface)
            .expect("xdg_surface for the probe window");
        super::decoration_test_support::SurfaceProbe::new(surface, state.globals.qh.clone())
    }

    pub(crate) fn keyboard_layout(&self) -> Box<dyn PlatformKeyboardLayout> {
        Box::new(self.0.borrow().keyboard_layout.clone())
    }

    pub(crate) fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        self.0
            .borrow()
            .outputs
            .iter()
            .map(|(id, output)| {
                Rc::new(WaylandDisplay {
                    id: id.clone(),
                    name: output.name.clone(),
                    bounds: output.bounds(output.scale as f32),
                    refresh_interval: output.refresh_interval,
                }) as Rc<dyn PlatformDisplay>
            })
            .collect()
    }

    pub(crate) fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        None
    }

    pub(crate) fn open_window(
        &self,
        handle: AnyWindowHandle,
        params: WindowParams,
    ) -> anyhow::Result<Box<dyn PlatformWindow>> {
        // Popups name their parent explicitly. Other kinds are parented to the focused window.
        let (parent, popup_grab) = match &params.kind {
            WindowKind::AnchoredPopup(options) => {
                let (parent, popup_grab) = self.popup_parent_and_grab(options)?;
                (Some(parent), popup_grab)
            }
            _ => {
                let parent = self
                    .0
                    .borrow()
                    .keyboard_focused_window
                    .clone()
                    .map(|focused| outside_popups(focused, WaylandWindowStatePtr::popup_parent));
                (parent, None)
            }
        };

        let mut state = self.0.borrow_mut();
        let target_output = params.display_id.and_then(|display_id| {
            let target_protocol_id: u64 = display_id.into();
            state
                .wl_outputs
                .iter()
                .find(|(id, _)| id.protocol_id() as u64 == target_protocol_id)
                .map(|(_, output)| output.clone())
        });

        let appearance = state.common.borrow().window_appearance();
        let compositor_gpu = state.compositor_gpu;

        let (window, surface_id) = WaylandWindow::new(
            handle,
            state.globals.clone(),
            state.renderer_context.clone(),
            compositor_gpu,
            WaylandClientStatePtr(Rc::downgrade(&self.0)),
            params,
            appearance,
            parent,
            popup_grab,
            target_output,
        )?;

        if window.0.needs_gpu_recovery() {
            WaylandClientStatePtr(Rc::downgrade(&self.0)).arm_gpu_recovery(&state);
        }
        if window.0.toplevel().is_some() {
            state.consume_startup_activation_token(&window.0.surface());
        }
        state.register_window(surface_id, window.0.clone());
        let mut scales = state.outputs.values().map(|output| output.scale);
        let scale = scales
            .next()
            .filter(|scale| scales.all(|other| other == *scale));
        drop(state);
        if let Some(scale) = scale {
            window.0.expect_output_scale(scale);
        }

        Ok(Box::new(window))
    }

    /// Finds the window that a popup is anchored to, and the press that lets the popup take a
    /// grab. Closes the open popups that keep it from taking one.
    fn popup_parent_and_grab(
        &self,
        options: &PopupOptions,
    ) -> anyhow::Result<(WaylandWindowStatePtr, Option<(u32, wl_seat::WlSeat)>)> {
        let state = self.0.borrow();
        let parent = state
            .windows
            .values()
            .find(|window| window.handle() == options.parent && !window.is_dismissed())
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("popup parent window not found"))?;
        // A popup grab must reference a press event or the compositor declines it and
        // immediately dismisses the popup, so use the most recent press serial, or no
        // grab before any press.
        let press = state.serial_tracker.latest_press_serial();
        // A popup that took no grab can't be the parent of one that does, which is a protocol
        // error as well.
        let can_grab =
            options.grab && (parent.popup_parent().is_none() || parent.is_grabbing_popup());
        let Some(serial) = press.filter(|_| can_grab) else {
            return Ok((parent, None));
        };
        let popup_grab = (serial.as_raw(), state.wl_seat.clone());

        // Only the popup that took the last grab can be the parent of the next one. Any other
        // parent is a protocol error, which disconnects the application.
        let is_below = |popup: &WaylandWindowStatePtr| {
            std::iter::successors(Some(parent.clone()), WaylandWindowStatePtr::popup_parent)
                .any(|window| window.ptr_eq(popup))
        };
        let popups_above = state
            .windows
            .values()
            .filter(|window| window.is_grabbing_popup() && !is_below(window))
            .cloned()
            .collect::<Vec<_>>();
        drop(state);
        for popup in popups_above {
            popup.dismiss_popup();
        }
        Ok((parent, Some(popup_grab)))
    }

    pub(crate) fn set_cursor_style(&self, style: CursorStyle) {
        let mut state = self.0.borrow_mut();

        let need_update = state.cursor_style != Some(style)
            && (state.mouse_focused_window.is_none()
                || state
                    .mouse_focused_window
                    .as_ref()
                    .is_some_and(|w| !w.is_blocked()));

        if !need_update {
            return;
        }

        Self::apply_cursor_style(&mut state, style);
    }

    fn apply_cursor_style(state: &mut WaylandClientState, style: CursorStyle) {
        state.cursor_style = Some(style);

        // Don't clobber the invisible cursor; restore reads back from `cursor_style`.
        if state.cursor_hidden_window.is_some() {
            return;
        }

        let serial = state.serial_tracker.get(SerialKind::MouseEnter);
        if let Some(tool) = state.tablets.active.as_ref() {
            if let Some(shape) = &state.tablets.shape {
                shape.set_shape(serial.as_raw(), to_shape(style));
            } else if let Some(window) = &state.mouse_focused_window {
                let scale = window.primary_output_scale();
                state.raster_cursor = Some((style, scale));
                let surface = state.tablets.surface.get_or_insert_with(|| {
                    state
                        .globals
                        .compositor
                        .create_surface(&state.globals.qh, ())
                });
                state.cursor.draw_icon(
                    surface,
                    cursor_style_to_icon_names(style),
                    scale,
                    |x, y| tool.set_cursor(serial.as_raw(), Some(surface), x, y),
                );
            }
        } else if let Some(device) = &state.cursor_shape_device {
            device.set_shape(serial.as_raw(), to_shape(style));
        } else if let Some(window) = &state.mouse_focused_window
            && let Some(pointer) = state.wl_pointer.clone()
        {
            let scale = window.primary_output_scale();
            state.set_raster_cursor(&pointer, serial.as_raw(), style, scale);
        }
    }

    pub(crate) fn hide_cursor_until_mouse_moves(&self) {
        self.0.borrow_mut().hide_cursor_until_mouse_moves();
    }

    pub(crate) fn is_cursor_visible(&self) -> bool {
        self.0.borrow().cursor_hidden_window.is_none()
    }

    pub(crate) fn open_uri(&self, uri: &str) {
        let state = self.0.borrow();
        if let (Some(activation), Some(context)) = (
            state.globals.activation.clone(),
            state.serial_tracker.activation_context(),
        ) {
            let token = activation
                .get_activation_token(&state.globals.qh, PendingActivation::Uri(uri.to_string()));
            token.set_serial(context.serial.as_raw(), &state.wl_seat);
            token.set_surface(&context.requesting_surface);
            token.commit();
        } else {
            let executor = state
                .common
                .borrow()
                .foreground_executor
                .background_executor();
            open_uri_internal(executor, uri, None, state.graphical_environment.clone());
        }
    }

    pub(crate) fn request_activation_token(
        &self,
    ) -> Option<futures::channel::mpsc::UnboundedReceiver<String>> {
        let state = self.0.borrow();
        let activation = state.globals.activation.clone()?;
        let context = state.serial_tracker.activation_context()?;
        let (program, receiver) = futures::channel::mpsc::unbounded();
        let token =
            activation.get_activation_token(&state.globals.qh, PendingActivation::Program(program));
        token.set_serial(context.serial.as_raw(), &state.wl_seat);
        token.set_surface(&context.requesting_surface);
        token.commit();
        Some(receiver)
    }

    pub(crate) fn reveal_path(&self, path: PathBuf) {
        let state = self.0.borrow();
        if let (Some(activation), Some(context)) = (
            state.globals.activation.clone(),
            state.serial_tracker.activation_context(),
        ) {
            let token =
                activation.get_activation_token(&state.globals.qh, PendingActivation::Path(path));
            token.set_serial(context.serial.as_raw(), &state.wl_seat);
            token.set_surface(&context.requesting_surface);
            token.commit();
        } else {
            let executor = state
                .common
                .borrow()
                .foreground_executor
                .background_executor();
            reveal_path_internal(executor, path, None, state.graphical_environment.clone());
        }
    }

    pub(crate) fn write_clipboard(&self, kind: gpui::ClipboardKind, item: gpui::ClipboardItem) {
        match kind {
            gpui::ClipboardKind::Standard => self.write_to_clipboard(item),
            gpui::ClipboardKind::Primary => self.write_to_primary(item),
        }
    }

    fn write_to_primary(&self, item: gpui::ClipboardItem) {
        let mut state = self.0.borrow_mut();
        let (Some(primary_selection_manager), Some(primary_selection)) = (
            state.globals.primary_selection_manager.clone(),
            state.primary_selection.clone(),
        ) else {
            return;
        };
        if state.mouse_focused_window.is_some() || state.keyboard_focused_window.is_some() {
            let Some(serial) = state.serial_tracker.selection_serial() else {
                log::warn!(
                    "Skipping Wayland primary selection ownership request because no keyboard or pointer press serial has been received"
                );
                return;
            };
            state.clipboard.set_primary(item);
            let data_source = primary_selection_manager.create_source(&state.globals.qh, ());
            for mime_type in TEXT_MIME_TYPES {
                data_source.offer(mime_type.to_string());
            }
            data_source.offer(state.clipboard.self_mime());
            primary_selection.set_selection(Some(&data_source), serial.as_raw());
            state.clipboard.bind_primary_source(data_source.id());
        }
    }

    fn write_to_clipboard(&self, item: gpui::ClipboardItem) {
        let mut state = self.0.borrow_mut();
        let (Some(data_device_manager), Some(data_device)) = (
            state.globals.data_device_manager.clone(),
            state.data_device.clone(),
        ) else {
            return;
        };
        if state.mouse_focused_window.is_some() || state.keyboard_focused_window.is_some() {
            let mime_types = Clipboard::mime_types(&item);
            let Some(serial) = state.serial_tracker.selection_serial() else {
                log::warn!(
                    "Skipping Wayland clipboard ownership request because no keyboard or pointer press serial has been received"
                );
                return;
            };
            state.clipboard.set(item);
            let data_source = data_device_manager
                .create_data_source(&state.globals.qh, DataSourceKind::Clipboard);
            for (mime_type, _) in state.clipboard.files().into_iter().flatten() {
                data_source.offer(mime_type.to_string());
            }
            for mime_type in mime_types {
                data_source.offer(mime_type);
            }
            data_source.offer(state.clipboard.source_mime(&data_source.id()));
            data_device.set_selection(Some(&data_source), serial.as_raw());
            let queue = state.globals.qh.clone();
            state.clipboard.bind_source(data_source.id(), &queue);
        }
    }

    pub(crate) fn invalidate_clipboard_reads(&self) {
        self.0.borrow_mut().clipboard.invalidate_reads();
    }

    pub(crate) fn read_clipboard(
        &self,
        kind: gpui::ClipboardKind,
        preferences: &gpui::ClipboardImagePreferences,
    ) -> Option<gpui::ClipboardItem> {
        let clipboard = &mut self.0.borrow_mut().clipboard;
        match kind {
            gpui::ClipboardKind::Standard => clipboard.read(preferences),
            gpui::ClipboardKind::Primary => clipboard.read_primary(preferences),
        }
    }

    /// Activates the most recently focused toplevel window of the app, unless one of its
    /// windows has the focus. During a file drop, activates the window with the files.
    pub(crate) fn activate(&self) {
        activate_app(&self.0);
    }

    pub(crate) fn active_window(&self) -> Option<AnyWindowHandle> {
        self.0
            .borrow_mut()
            .keyboard_focused_window
            .as_ref()
            .map(|window| window.handle())
    }

    pub(crate) fn window_stack(&self) -> Option<Vec<AnyWindowHandle>> {
        let state = self.0.borrow();
        Some(
            state
                .windows_from_top()
                .map(|window| window.handle())
                .collect(),
        )
    }

    pub(crate) fn apply_appearance(&self) {
        apply_appearance(&self.0);
    }

    pub(crate) fn compositor_name(&self) -> &'static str {
        "Wayland"
    }

    pub(crate) fn window_identifier(
        &self,
    ) -> impl Future<Output = Option<WindowIdentifier>> + Send + 'static {
        async fn inner(surface: Option<wl_surface::WlSurface>) -> Option<WindowIdentifier> {
            if let Some(surface) = surface {
                ashpd::WindowIdentifier::from_wayland(&surface).await
            } else {
                None
            }
        }

        let client_state = self.0.borrow();
        let parent = client_state.portal_parent_window();
        inner(parent.map(|window| window.surface()))
    }
}

struct DmabufProbeState {
    device: Option<u64>,
}

impl Dispatch<zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1, ()> for DmabufProbeState {
    fn event(
        _: &mut Self,
        _: &zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1,
        _: zwp_linux_dmabuf_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1, ()> for DmabufProbeState {
    fn event(
        state: &mut Self,
        _: &zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1,
        event: zwp_linux_dmabuf_feedback_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zwp_linux_dmabuf_feedback_v1::Event::MainDevice { device } = event {
            if let Ok(bytes) = <[u8; 8]>::try_from(device.as_slice()) {
                state.device = Some(u64::from_ne_bytes(bytes));
            }
        }
    }
}

fn detect_compositor_gpu(
    connection: &Connection,
    globals: &GlobalList,
) -> Option<CompositorGpuHint> {
    let mut event_queue = connection.new_event_queue();
    let queue_handle = event_queue.handle();

    let dmabuf: zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1 =
        globals.bind(&queue_handle, 4..=4, ()).ok()?;
    let feedback = dmabuf.get_default_feedback(&queue_handle, ());

    let mut state = DmabufProbeState { device: None };

    event_queue.roundtrip(&mut state).ok()?;

    feedback.destroy();
    dmabuf.destroy();

    crate::linux::compositor_gpu_hint_from_dev_t(state.device?)
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        globals: &GlobalListContents,
        connection: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();

        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => match &interface[..] {
                "wl_seat" if state.wl_seat_global.is_none() => {
                    state.replace_seat(registry, name, version, qh);
                }
                "wl_output" => {
                    let Ok(version) = wl_output_version(version) else {
                        log::error!("ignoring wl_output below the required version");
                        return;
                    };
                    let output = registry.bind::<wl_output::WlOutput, _, _>(name, version, qh, ());

                    let xdg_output = state
                        .globals
                        .xdg_output_manager
                        .as_ref()
                        .map(|manager| manager.get_xdg_output(&output, qh, output.id()));
                    state.in_progress_outputs.insert(
                        output.id(),
                        InProgressOutput {
                            xdg_output,
                            ..InProgressOutput::default()
                        },
                    );
                    state.output_globals.insert(name, output.id());
                    state.wl_outputs.insert(output.id(), output);
                }
                _ => {}
            },
            wl_registry::Event::GlobalRemove { name } if state.wl_seat_global == Some(name) => {
                state.wl_seat_global = None;
                let other_seat = globals.with_list(|globals| {
                    globals
                        .iter()
                        .find(|global| global.interface == "wl_seat")
                        .map(|global| (global.name, global.version))
                });
                let seat = state.wl_seat.clone();
                drop(state);
                this.remove_tablet_seat();
                // The compositor sends nothing more to the devices of this seat.
                let no_devices = wl_seat::Event::Capabilities {
                    capabilities: WEnum::Value(wl_seat::Capability::empty()),
                };
                <Self as Dispatch<_, _>>::event(this, &seat, no_devices, &(), connection, qh);
                if let Some((name, version)) = other_seat {
                    client
                        .borrow_mut()
                        .replace_seat(registry, name, version, qh);
                }
            }
            wl_registry::Event::GlobalRemove { name } => {
                let Some(id) = state.output_globals.remove(&name) else {
                    return;
                };
                let was_complete = state.outputs.remove(&id).is_some();
                if let Some(xdg_output) = state
                    .in_progress_outputs
                    .remove(&id)
                    .and_then(|output| output.xdg_output)
                {
                    xdg_output.destroy();
                }
                if let Some(output) = state.wl_outputs.remove(&id)
                    && output.version() >= wl_output::REQ_RELEASE_SINCE
                {
                    output.release();
                }
                let windows = state.windows.values().cloned().collect::<Vec<_>>();
                drop(state);
                for window in windows {
                    window.outputs_changed(Some(&id));
                }
                if was_complete {
                    this.report_displays_changed();
                }
            }
            _ => {}
        }
    }
}

delegate_noop!(WaylandClientStatePtr: ignore xdg_activation_v1::XdgActivationV1);
delegate_noop!(WaylandClientStatePtr: ignore xdg_system_bell_v1::XdgSystemBellV1);
delegate_noop!(WaylandClientStatePtr: ignore zxdg_output_manager_v1::ZxdgOutputManagerV1);
delegate_noop!(WaylandClientStatePtr: ignore wl_compositor::WlCompositor);
delegate_noop!(WaylandClientStatePtr: ignore wp_cursor_shape_device_v1::WpCursorShapeDeviceV1);
delegate_noop!(WaylandClientStatePtr: ignore wp_cursor_shape_manager_v1::WpCursorShapeManagerV1);
delegate_noop!(WaylandClientStatePtr: ignore wl_data_device_manager::WlDataDeviceManager);
delegate_noop!(WaylandClientStatePtr: ignore zwp_primary_selection_device_manager_v1::ZwpPrimarySelectionDeviceManagerV1);
delegate_noop!(WaylandClientStatePtr: ignore wl_shm::WlShm);
delegate_noop!(WaylandClientStatePtr: ignore wl_shm_pool::WlShmPool);
delegate_noop!(WaylandClientStatePtr: ignore wl_buffer::WlBuffer);

impl Dispatch<wl_buffer::WlBuffer, BufferAvailability> for WaylandClientStatePtr {
    fn event(
        _: &mut Self,
        _: &wl_buffer::WlBuffer,
        event: wl_buffer::Event,
        buffer: &BufferAvailability,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_buffer::Event::Release = event {
            buffer.released();
        }
    }
}
delegate_noop!(WaylandClientStatePtr: ignore wl_region::WlRegion);
delegate_noop!(WaylandClientStatePtr: ignore wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1);
delegate_noop!(WaylandClientStatePtr: ignore zxdg_decoration_manager_v1::ZxdgDecorationManagerV1);
delegate_noop!(WaylandClientStatePtr: ignore zwlr_layer_shell_v1::ZwlrLayerShellV1);
delegate_noop!(WaylandClientStatePtr: ignore xdg_positioner::XdgPositioner);
delegate_noop!(WaylandClientStatePtr: ignore org_kde_kwin_blur_manager::OrgKdeKwinBlurManager);
delegate_noop!(WaylandClientStatePtr: ignore ext_background_effect_manager_v1::ExtBackgroundEffectManagerV1);
delegate_noop!(WaylandClientStatePtr: ignore ext_background_effect_surface_v1::ExtBackgroundEffectSurfaceV1);
delegate_noop!(WaylandClientStatePtr: ignore zwp_text_input_manager_v3::ZwpTextInputManagerV3);
delegate_noop!(WaylandClientStatePtr: ignore org_kde_kwin_blur::OrgKdeKwinBlur);
delegate_noop!(WaylandClientStatePtr: ignore wp_viewporter::WpViewporter);
delegate_noop!(WaylandClientStatePtr: ignore wp_viewport::WpViewport);

impl Dispatch<WlCallback, ObjectId> for WaylandClientStatePtr {
    fn event(
        state: &mut WaylandClientStatePtr,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        surface_id: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        // The callback's timestamp uses a clock the protocol leaves unspecified,
        // so frame timing measures from receipt, as the other platforms do.
        if let wl_callback::Event::Done { .. } = event {
            let signal_at = PlatformFrameSignal::capture(Instant::now);
            let client = state.get_client();
            let mut state = client.borrow_mut();
            state.due_frames.push((surface_id.clone(), signal_at));
        }
    }
}

pub(crate) fn get_window(
    state: &mut RefMut<WaylandClientState>,
    surface_id: &ObjectId,
) -> Option<WaylandWindowStatePtr> {
    state.windows.get(surface_id).cloned()
}

impl WaylandClientStatePtr {
    fn dispatch_to_window(
        &self,
        surface_id: &ObjectId,
        handle: impl FnOnce(WaylandWindowStatePtr),
    ) {
        let client = self.get_client();
        let window = get_window(&mut client.borrow_mut(), surface_id);
        if let Some(window) = window {
            handle(window);
        }
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        surface: &wl_surface::WlSurface,
        event: <wl_surface::WlSurface as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        // The scale is known once the event is handled. The display ID can stay the
        // same when the surface comes back to the same monitor.
        let _refresh_cursor = matches!(
            event,
            wl_surface::Event::Enter { .. } | wl_surface::Event::Leave { .. }
        )
        .then(|| gpui_util::defer(|| client.borrow_mut().refresh_cursor_scale()));
        let mut state = client.borrow_mut();

        let Some(window) = get_window(&mut state, &surface.id()) else {
            return;
        };
        let entered_output = if let wl_surface::Event::Enter { output } = &event {
            let id = output.id();
            if !state.wl_outputs.contains_key(&id) {
                return;
            }
            state.outputs.get(&id).cloned()
        } else {
            None
        };
        drop(state);

        window.handle_surface_event(event, entered_output);
    }
}

impl Dispatch<wl_output::WlOutput, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        output: &wl_output::WlOutput,
        event: <wl_output::WlOutput as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();

        let Some(in_progress_output) = state.in_progress_outputs.get_mut(&output.id()) else {
            return;
        };

        let Some(complete) = in_progress_output.handle_event(event) else {
            return;
        };
        let id = output.id();
        state.outputs.insert(id.clone(), complete.clone());
        let windows = state.windows.values().cloned().collect::<Vec<_>>();
        drop(state);
        for window in windows {
            window.handle_output_changed(&id, &complete);
        }
        this.report_displays_changed();
    }
}

impl Dispatch<zxdg_output_v1::ZxdgOutputV1, ObjectId> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &zxdg_output_v1::ZxdgOutputV1,
        event: zxdg_output_v1::Event,
        output_id: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();
        let Some(output) = state.in_progress_outputs.get_mut(output_id) else {
            return;
        };
        match event {
            zxdg_output_v1::Event::LogicalPosition { x, y } => {
                output.logical_position = Some(point(px(x as f32), px(y as f32)));
            }
            zxdg_output_v1::Event::LogicalSize { width, height } => {
                output.logical_size = Some(size(px(width as f32), px(height as f32)));
            }
            // The same name as `wl_output` has since version 4.
            zxdg_output_v1::Event::Name { name } => {
                output.name = Some(name);
            }
            _ => {}
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ObjectId> for WaylandClientStatePtr {
    fn event(
        state: &mut Self,
        _: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        surface_id: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = state.get_client();
        let mut state = client.borrow_mut();
        let Some(window) = get_window(&mut state, surface_id) else {
            return;
        };
        drop(state);
        window.prepare_configure();
        window.handle_xdg_surface_event(event);
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ObjectId> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        event: <xdg_toplevel::XdgToplevel as Proxy>::Event,
        surface_id: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        this.dispatch_to_window(surface_id, |window| {
            if window.handle_toplevel_event(event) {
                window.close();
            }
        });
    }
}

impl Dispatch<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1, ObjectId> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
        event: <zwlr_layer_surface_v1::ZwlrLayerSurfaceV1 as Proxy>::Event,
        surface_id: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();
        let Some(window) = get_window(&mut state, surface_id) else {
            return;
        };

        drop(state);
        window.prepare_configure();
        let should_close = window.handle_layersurface_event(event);

        if should_close {
            // Close logic will be handled in drop_window()
            window.close();
        }
    }
}

impl Dispatch<xdg_popup::XdgPopup, ObjectId> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &xdg_popup::XdgPopup,
        event: <xdg_popup::XdgPopup as Proxy>::Event,
        surface_id: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        this.dispatch_to_window(surface_id, |window| {
            if window.handle_popup_event(event) {
                window.close();
            }
        });
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for WaylandClientStatePtr {
    fn event(
        _: &mut Self,
        wm_base: &xdg_wm_base::XdgWmBase,
        event: <xdg_wm_base::XdgWmBase as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm_base.pong(serial);
        }
    }
}

impl Dispatch<xdg_activation_token_v1::XdgActivationTokenV1, PendingActivation>
    for WaylandClientStatePtr
{
    fn event(
        this: &mut Self,
        token: &xdg_activation_token_v1::XdgActivationTokenV1,
        event: <xdg_activation_token_v1::XdgActivationTokenV1 as Proxy>::Event,
        pending_activation: &PendingActivation,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();

        if let xdg_activation_token_v1::Event::Done { token } = event {
            let executor = state
                .common
                .borrow()
                .foreground_executor
                .background_executor();
            let environment = state.graphical_environment.clone();
            match pending_activation {
                PendingActivation::Uri(uri) => {
                    open_uri_internal(executor, uri, Some(token), environment)
                }
                PendingActivation::Path(path) => {
                    reveal_path_internal(executor, path.clone(), Some(token), environment)
                }
                PendingActivation::Program(program) => {
                    program.unbounded_send(token).log_err();
                }
                PendingActivation::Window(window) => {
                    let activation = state.globals.activation.clone();
                    if let (Some(window), Some(activation)) =
                        (get_window(&mut state, window), activation)
                    {
                        activation.activate(token, &window.surface());
                    }
                }
            }
        }

        token.destroy();
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        connection: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities {
            capabilities: WEnum::Value(capabilities),
        } = event
        {
            // The last move can change the cursor, which still needs the pointer.
            this.send_pending_mouse_move();
            let client = this.get_client();
            let mut state = client.borrow_mut();
            if !capabilities.contains(wl_seat::Capability::Keyboard) {
                if let Some(wl_keyboard) = state.wl_keyboard.take() {
                    wl_keyboard.release();
                    end_keyboard_focus(state);
                    state = client.borrow_mut();
                }
            } else if state.wl_keyboard.is_none() {
                let keyboard = seat.get_keyboard(qh, ());

                if let Some(text_input) = state.text_input.take() {
                    state.ime_surface = None;
                    text_input.destroy();
                    state.ime_pending = PendingIme::default();
                    state.ime_commits = 0;
                    state.ime_session = 0;
                    state.composing = false;
                }

                state.text_input = state
                    .globals
                    .text_input_manager
                    .as_ref()
                    .map(|text_input_manager| text_input_manager.get_text_input(seat, qh, ()));

                state.wl_keyboard = Some(keyboard);
            }
            if !capabilities.contains(wl_seat::Capability::Touch) {
                if let Some(wl_touch) = state.wl_touch.take() {
                    drop(state);
                    // The compositor sends nothing more to this touchscreen, not even a cancel.
                    this.cancel_touches();
                    wl_touch.release();
                    state = client.borrow_mut();
                }
            } else if state.wl_touch.is_none() {
                state.wl_touch = Some(seat.get_touch(qh, ()));
            }
            if !capabilities.contains(wl_seat::Capability::Pointer) {
                if let Some(wl_pointer) = state.wl_pointer.take() {
                    if let Some(cursor_shape_device) = state.cursor_shape_device.take() {
                        cursor_shape_device.destroy();
                    }
                    if let Some(hold_gesture) = state.hold_gesture.take() {
                        hold_gesture.destroy();
                    }
                    let pinch_gesture = state.pinch_gesture.take();
                    let window = state.mouse_focused_window.clone();
                    drop(state);
                    // The compositor sends nothing more to this pointer, not even that it left.
                    if let Some(window) = window {
                        let leave = wl_pointer::Event::Leave {
                            serial: 0,
                            surface: window.surface(),
                        };
                        <Self as Dispatch<_, _>>::event(
                            this,
                            &wl_pointer,
                            leave,
                            &(),
                            connection,
                            qh,
                        );
                    }
                    wl_pointer.release();
                    if let Some(pinch_gesture) = pinch_gesture {
                        let cancel = zwp_pointer_gesture_pinch_v1::Event::End {
                            serial: 0,
                            time: 0,
                            cancelled: 1,
                        };
                        <Self as Dispatch<_, _>>::event(
                            this,
                            &pinch_gesture,
                            cancel,
                            &(),
                            connection,
                            qh,
                        );
                        pinch_gesture.destroy();
                    }
                }
            } else if state.wl_pointer.is_none() {
                let pointer = seat.get_pointer(qh, ());

                if let Some(cursor_shape_device) = state.cursor_shape_device.take() {
                    cursor_shape_device.destroy();
                }

                state.cursor_shape_device = state
                    .globals
                    .cursor_shape_manager
                    .as_ref()
                    .map(|cursor_shape_manager| cursor_shape_manager.get_pointer(&pointer, qh, ()));

                if let Some(hold_gesture) = state.hold_gesture.take() {
                    hold_gesture.destroy();
                }
                state.hold_gesture = state
                    .globals
                    .gesture_manager
                    .as_ref()
                    .filter(|gesture_manager| {
                        gesture_manager.version()
                            >= zwp_pointer_gestures_v1::REQ_GET_HOLD_GESTURE_SINCE
                    })
                    .map(|gesture_manager| gesture_manager.get_hold_gesture(&pointer, qh, ()));

                if let Some(pinch_gesture) = state.pinch_gesture.take() {
                    pinch_gesture.destroy();
                }
                state.pinch_gesture = state.globals.gesture_manager.as_ref().map(
                    |gesture_manager: &zwp_pointer_gestures_v1::ZwpPointerGesturesV1| {
                        gesture_manager.get_pinch_gesture(&pointer, qh, ())
                    },
                );

                state.wl_pointer = Some(pointer);
            }
        }
    }
}

impl WaylandClientStatePtr {
    /// Ends the fingers on the touchscreen without lifting them.
    fn cancel_touches(&self) {
        let client = self.get_client();
        let fingers = client.borrow_mut().touches.cancel_all();
        for (surface, event) in fingers {
            let window = get_window(&mut client.borrow_mut(), &surface);
            if let Some(window) = window {
                window.handle_input(PlatformInput::Touch(event));
            }
        }
    }
}

impl Dispatch<wl_touch::WlTouch, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        wl_touch: &wl_touch::WlTouch,
        event: wl_touch::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();
        // The events of a released touchscreen can still be queued.
        if state.wl_touch.as_ref() != Some(wl_touch) {
            return;
        }
        let at = |x: f64, y: f64| point(px(x as f32), px(y as f32));
        let mut tapped = false;
        let (target, event) = match event {
            wl_touch::Event::Down {
                serial,
                time,
                surface,
                id,
                x,
                y,
            } => {
                let Some(window) = get_window(&mut state, &surface.id()) else {
                    return;
                };
                if window.is_blocked() {
                    return;
                }
                // A press that a window move or a popup can name.
                state.serial_tracker.update_with_focused_surface(
                    SerialKind::MousePress,
                    serial,
                    Some(surface.clone()),
                );
                let event =
                    state
                        .touches
                        .down(id as u64, surface.id(), at(x, y), time, Instant::now());
                (Some(window), event)
            }
            wl_touch::Event::Motion { time, id, x, y } => {
                let Some((surface, event)) = state.touches.moved(id as u64, at(x, y), time) else {
                    return;
                };
                (get_window(&mut state, &surface), event)
            }
            wl_touch::Event::Up { time, id, .. } => {
                tapped = state.touches.tapped(id as u64, None);
                let Some((surface, event)) = state.touches.up(id as u64, None, time) else {
                    return;
                };
                (get_window(&mut state, &surface), event)
            }
            wl_touch::Event::Cancel => {
                drop(state);
                this.cancel_touches();
                return;
            }
            _ => return,
        };
        drop(state);
        // The app takes a tap for a click, so it ends the composition as a press does.
        if tapped {
            this.end_composition_on_press();
        }
        if let Some(window) = target {
            window.handle_input(PlatformInput::Touch(event));
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        keyboard: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        this.send_pending_mouse_move();
        let client = this.get_client();
        let mut state = client.borrow_mut();
        // События освобождённой клавиатуры могли остаться в очереди.
        if state.wl_keyboard.as_ref() != Some(keyboard) {
            return;
        }
        match event {
            wl_keyboard::Event::RepeatInfo { rate, delay } => {
                state.repeat.interval = Duration::from_secs(1)
                    .checked_div(rate.max(0) as u32)
                    .filter(|interval| !interval.is_zero());
                state.repeat.delay = Duration::from_millis(delay.max(0) as u64);
                if state.repeat.interval.is_none() {
                    // Повтор могут включить снова ещё до срабатывания старого таймера.
                    state.repeat.current_keycode = None;
                }
            }
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(format),
                fd,
                size,
                ..
            } => {
                if format != wl_keyboard::KeymapFormat::XkbV1 {
                    log::error!("Received keymap format {:?}, expected XkbV1", format);
                    return;
                }
                let xkb_context = match new_xkb_context() {
                    Ok(context) => context,
                    Err(error) => {
                        log::error!("Failed to process Wayland keymap: {error:#}");
                        return;
                    }
                };
                let Some(keymap) = keymap_from_fd(&xkb_context, fd, size as usize).log_err() else {
                    return;
                };
                let mut keymap_state = xkb::State::new(&keymap);
                // The modifiers and the layout last until the next `modifiers` event, which only
                // comes when they change.
                if let Some(previous) = &state.keymap_state {
                    keymap_state.update_mask(
                        previous.serialize_mods(xkb::STATE_MODS_DEPRESSED),
                        previous.serialize_mods(xkb::STATE_MODS_LATCHED),
                        previous.serialize_mods(xkb::STATE_MODS_LOCKED),
                        0,
                        0,
                        previous.serialize_layout(xkb::STATE_LAYOUT_LOCKED),
                    );
                }
                state.keymap_state = Some(keymap_state);
                // Compose sequences come from the locale, so one can go on with a new keymap.
                if state.compose_state.is_none() {
                    state.compose_loader = Some(ComposeLoader::new(&xkb_context));
                }
                drop(state);

                this.handle_keyboard_layout_change();
            }
            wl_keyboard::Event::Enter { surface, .. } => {
                state.keyboard_focused_window = get_window(&mut state, &surface.id());
                if let Some(focused) = state.keyboard_focused_window.clone() {
                    state.raise_focused_window(&focused);
                }
                state.enter_token = Some(());
            }
            wl_keyboard::Event::Leave { surface, .. } => {
                if state
                    .keyboard_focused_window
                    .as_ref()
                    .is_some_and(|window| window.surface() != surface)
                {
                    return;
                }
                end_keyboard_focus(state);
            }
            wl_keyboard::Event::Modifiers {
                mods_depressed,
                mods_latched,
                mods_locked,
                group,
                ..
            } => {
                let focused_window = state.keyboard_focused_window.clone();

                let mut layout_changed = false;
                if let Some(mut keymap_state) = state.keymap_state.take() {
                    let changed = keymap_state.update_mask(
                        mods_depressed,
                        mods_latched,
                        mods_locked,
                        0,
                        0,
                        group,
                    );
                    layout_changed = changed & xkb::STATE_LAYOUT_EFFECTIVE != 0;
                    state.modifiers = modifiers_from_xkb(&keymap_state);
                    state.capslock = capslock_from_xkb(&keymap_state);
                    state.keymap_state = Some(keymap_state);
                }

                let input = PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                    modifiers: state.modifiers,
                    capslock: state.capslock,
                });
                drop(state);

                if let Some(focused_window) = focused_window {
                    // wl_keyboard.enter is followed by a modifiers snapshot. Activate with
                    // that state so already-held modifiers aren't mistaken for new presses.
                    focused_window.set_focused(true);
                    focused_window.handle_input(input);
                }

                if layout_changed {
                    this.handle_keyboard_layout_change();
                }
            }
            wl_keyboard::Event::Key {
                serial,
                key,
                state: WEnum::Value(key_state),
                ..
            } => {
                if key_state == wl_keyboard::KeyState::Pressed {
                    let focused_surface = state
                        .keyboard_focused_window
                        .as_ref()
                        .map(|window| window.surface());
                    state.serial_tracker.update_with_focused_surface(
                        SerialKind::KeyPress,
                        serial,
                        focused_surface,
                    );
                }

                let focused_window = state.keyboard_focused_window.clone();
                let Some(focused_window) = focused_window else {
                    return;
                };

                let Some(keymap_state) = state.keymap_state.as_ref() else {
                    return;
                };
                let keycode = Keycode::from(key + MIN_KEYCODE);
                let keysym = keymap_state.key_get_one_sym(keycode);

                match key_state {
                    wl_keyboard::KeyState::Pressed if !keysym.is_modifier_key() => {
                        let mut keystroke =
                            keystroke_from_xkb(keymap_state, state.modifiers, keycode);
                        let mut compose_status = xkb::Status::Nothing;
                        // Keys with other modifiers insert no text, so they don't compose it
                        // either.
                        let state_mut = &mut *state;
                        if state_mut.modifiers.is_subset_of(&Modifiers::shift())
                            && let Some(mut compose) = take_compose_state(
                                &mut state_mut.compose_state,
                                &mut state_mut.compose_loader,
                            )
                        {
                            if let Some(field) = state.compose_field.take() {
                                drop(state);
                                let continues = field.continues_in(focused_window.compose_field());
                                state = client.borrow_mut();
                                if !continues {
                                    compose.reset();
                                    state.pre_edit_text = None;
                                }
                            }
                            compose.feed(keysym);
                            compose_status = compose.status();
                            match compose_status {
                                xkb::Status::Composing => {
                                    keystroke.key_char = None;
                                    state.pre_edit_text =
                                        compose.utf8().or(keystroke_underlying_dead_key(keysym));
                                    let pre_edit =
                                        state.pre_edit_text.clone().unwrap_or(String::default());
                                    drop(state);
                                    focused_window
                                        .handle_ime(ImeInput::SetMarkedText(pre_edit, None));
                                    state = client.borrow_mut();
                                }

                                xkb::Status::Composed => {
                                    state.pre_edit_text.take();
                                    apply_composed_text(&mut keystroke, &compose);
                                }
                                xkb::Status::Cancelled => {
                                    let pre_edit = state.pre_edit_text.take();
                                    let new_pre_edit = keystroke_underlying_dead_key(keysym);
                                    state.pre_edit_text = new_pre_edit.clone();
                                    drop(state);
                                    if let Some(pre_edit) = pre_edit {
                                        focused_window.handle_ime(ImeInput::InsertText(pre_edit));
                                    }
                                    if let Some(current_key) = new_pre_edit {
                                        focused_window
                                            .handle_ime(ImeInput::SetMarkedText(current_key, None));
                                    }
                                    compose.feed(keysym);
                                    state = client.borrow_mut();
                                }
                                _ => {}
                            }
                            if compose.status() == xkb::Status::Composing {
                                drop(state);
                                let field = focused_window.compose_field();
                                state = client.borrow_mut();
                                state.compose_field = Some(field);
                            }
                            state.compose_state = Some(compose);
                        }
                        // Из одного кода клавиши нельзя восстановить составной символ
                        // или незавершённую последовательность Compose.
                        state.repeat.composed = matches!(
                            compose_status,
                            xkb::Status::Composing | xkb::Status::Composed
                        )
                        .then(|| (keycode, keystroke.clone()));
                        let WaylandClientState {
                            keymap_state,
                            repeat,
                            ..
                        } = &mut *state;
                        if let Some(keymap) = keymap_state.as_ref()
                            && let Some(id) = repeat.start(keycode, keymap)
                        {
                            let this = this.clone();
                            state
                                .loop_handle
                                .insert_source(
                                    Timer::from_duration(state.repeat.delay),
                                    move |event_timestamp, _metadata, _| {
                                        let Some(client) = this.try_get_client() else {
                                            return TimeoutAction::Drop;
                                        };
                                        let state = client.borrow();
                                        let Some(repeat_interval) = state.repeat.interval_for(id)
                                        else {
                                            return TimeoutAction::Drop;
                                        };
                                        let Some(focused_window) =
                                            state.keyboard_focused_window.clone()
                                        else {
                                            return TimeoutAction::Drop;
                                        };
                                        let Some(keystroke) = state.repeated_keystroke(keycode)
                                        else {
                                            return TimeoutAction::Drop;
                                        };
                                        drop(state);
                                        focused_window.handle_input(PlatformInput::KeyDown(
                                            KeyDownEvent {
                                                keystroke,
                                                is_held: true,
                                                prefer_character_input: false,
                                            },
                                        ));

                                        // If the new scheduled time is in the past the event will repeat as soon as possible
                                        TimeoutAction::ToInstant(event_timestamp + repeat_interval)
                                    },
                                )
                                .log_err();
                        }

                        state.pressed_keys.insert(keycode, keystroke.key.clone());
                        drop(state);
                        focused_window.handle_input(PlatformInput::KeyDown(KeyDownEvent {
                            keystroke,
                            is_held: false,
                            prefer_character_input: false,
                        }));
                    }
                    wl_keyboard::KeyState::Repeated if !keysym.is_modifier_key() => {
                        let Some(keystroke) = state.repeated_keystroke(keycode) else {
                            return;
                        };
                        let input = PlatformInput::KeyDown(KeyDownEvent {
                            keystroke,
                            is_held: true,
                            prefer_character_input: false,
                        });
                        drop(state);
                        focused_window.handle_input(input);
                    }
                    wl_keyboard::KeyState::Released if !keysym.is_modifier_key() => {
                        let mut keystroke =
                            keystroke_from_xkb(keymap_state, state.modifiers, keycode);
                        // Shift may be up already, or a dead key composed another character.
                        if let Some(key) = state.pressed_keys.remove(&keycode) {
                            keystroke.key = key;
                        }
                        let input = PlatformInput::KeyUp(KeyUpEvent { keystroke });

                        if state.repeat.current_keycode == Some(keycode) {
                            state.repeat.current_keycode = None;
                        }
                        state
                            .repeat
                            .composed
                            .take_if(|(composed, _)| *composed == keycode);

                        drop(state);
                        focused_window.handle_input(input);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

fn keymap_from_fd(context: &xkb::Context, fd: OwnedFd, size: usize) -> anyhow::Result<xkb::Keymap> {
    let file = File::from(fd);
    anyhow::ensure!(
        size > 0 && size as u64 <= file.metadata()?.len(),
        "invalid Wayland keymap size: {size}"
    );
    // SAFETY: The compositor doesn't modify the keymap after sending it, and the mapping is
    // private and read-only.
    let mapped_keymap = unsafe {
        memmap2::MmapOptions::new()
            .len(size)
            .map_copy_read_only(&file)
    }
    .context("mapping the keymap")?;
    let keymap_text = mapped_keymap
        .split(|byte| *byte == 0)
        .next()
        .unwrap_or_default();
    // SAFETY: The context is valid, and libxkbcommon reads only `keymap_text.len()` bytes of
    // `keymap_text`, which outlives the call.
    let keymap = unsafe {
        xkb::ffi::xkb_keymap_new_from_buffer(
            context.get_raw_ptr(),
            keymap_text.as_ptr().cast(),
            keymap_text.len(),
            XKB_KEYMAP_FORMAT_TEXT_V1,
            KEYMAP_COMPILE_NO_FLAGS,
        )
    };
    anyhow::ensure!(
        !keymap.is_null(),
        "libxkbcommon could not compile the keymap"
    );
    // SAFETY: The keymap is non-null, and `Keymap` takes over the one reference that
    // `xkb_keymap_new_from_buffer` returned.
    Ok(unsafe { xkb::Keymap::from_raw_ptr(keymap) })
}

/// GNOME ends the composition of a window that loses the focus, and sends its text after the
/// keyboard has left the window and before the text input does. Returns whether the event was
/// about such a composition.
fn finish_composition_without_keyboard(
    client: &RefCell<WaylandClientState>,
    event: &zwp_text_input_v3::Event,
) -> bool {
    let mut state = client.borrow_mut();
    match event {
        zwp_text_input_v3::Event::Enter { surface } => state.ime_surface = Some(surface.id()),
        zwp_text_input_v3::Event::Leave { .. } => state.ime_surface = None,
        _ => {}
    }
    let Some(surface) = state.ime_surface.clone() else {
        return false;
    };
    let keyboard_window = state.keyboard_focused_window.as_ref();
    if keyboard_window.is_some_and(|window| window.surface().id() == surface) {
        return false;
    }
    match event {
        zwp_text_input_v3::Event::CommitString { text } => {
            let window = get_window(&mut state, &surface);
            drop(state);
            if let (Some(window), Some(text)) = (window, text) {
                window.handle_ime(ImeInput::InsertText(text.clone()));
            }
            true
        }
        zwp_text_input_v3::Event::PreeditString { .. }
        | zwp_text_input_v3::Event::DeleteSurroundingText { .. } => true,
        _ => false,
    }
}

impl Dispatch<zwp_text_input_v3::ZwpTextInputV3, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        text_input: &zwp_text_input_v3::ZwpTextInputV3,
        event: <zwp_text_input_v3::ZwpTextInputV3 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        if finish_composition_without_keyboard(&client, &event) {
            return;
        }
        let mut state = client.borrow_mut();
        match event {
            zwp_text_input_v3::Event::Enter { .. } => {
                let window = state.keyboard_focused_window.clone();
                drop(state);
                if window.is_none_or(|window| window.accepts_ime()) {
                    this.enable_ime();
                } else {
                    client.borrow_mut().ime_enabled = Some(false);
                }
            }
            zwp_text_input_v3::Event::Leave { .. } => {
                // The input method can leave alone, for example when it exits. It took the
                // composition with it, and the client has to remove the preedit.
                let composing = state.composing;
                let window = state.keyboard_focused_window.clone();
                drop(state);
                this.disable_ime();
                if let Some(window) = window.filter(|_| composing) {
                    window.handle_ime(ImeInput::DeleteText);
                }
            }
            zwp_text_input_v3::Event::CommitString { text } => {
                state.ime_pending.commit = text;
            }
            zwp_text_input_v3::Event::PreeditString {
                text,
                cursor_begin,
                cursor_end,
            } => {
                state.ime_pending.preedit = text.map(|text| {
                    let range = utf8_byte_range_to_utf16_range(&text, cursor_begin, cursor_end);
                    (text, range)
                });
            }
            zwp_text_input_v3::Event::DeleteSurroundingText {
                before_length,
                after_length,
            } => {
                state.ime_pending.delete = Some((before_length as usize, after_length as usize));
            }
            zwp_text_input_v3::Event::Done { serial } => {
                state.serial_tracker.update(SerialKind::InputMethod, serial);
                let pending = mem::take(&mut state.ime_pending);
                if state.ime_enabled != Some(true) || is_stale_ime_event(serial, state.ime_session)
                {
                    return;
                }
                let composing = pending
                    .preedit
                    .as_ref()
                    .is_some_and(|(text, _)| !text.is_empty());
                let was_composing = mem::replace(&mut state.composing, composing);
                let Some(window) = state.keyboard_focused_window.clone() else {
                    return;
                };
                let caps_lock = state.capslock.on;
                drop(state);

                let committed = pending.commit.is_some();
                match (pending.delete, pending.commit) {
                    (Some((before, after)), commit) => {
                        window.handle_ime(ImeInput::ReplaceSurrounding {
                            before,
                            after,
                            text: commit.unwrap_or_default(),
                        });
                    }
                    // IBus can intercept ASCII shortcuts. Keep composed text like `か` or `相`
                    // out of key dispatch so bindings don't consume it.
                    (None, Some(commit)) if commit.len() == 1 && !was_composing => {
                        // Name the key as bindings do, like `space` and `shift-g`.
                        let modifiers = Modifiers {
                            shift: !caps_lock && commit.chars().all(|c| c.is_ascii_uppercase()),
                            ..Modifiers::default()
                        };
                        let key = match commit.as_str() {
                            " " => "space".to_owned(),
                            _ => commit.to_ascii_lowercase(),
                        };
                        window.handle_input(PlatformInput::KeyDown(KeyDownEvent {
                            keystroke: Keystroke {
                                modifiers,
                                key,
                                key_char: Some(commit),
                            },
                            is_held: false,
                            prefer_character_input: false,
                        }));
                    }
                    (None, Some(commit)) => window.handle_ime(ImeInput::InsertText(commit)),
                    (None, None) => {}
                }
                if let Some((text, range)) = pending.preedit {
                    window.handle_ime(ImeInput::SetMarkedText(text, range));
                } else if !committed {
                    window.handle_ime(ImeInput::DeleteText);
                }

                // The handler may have ended this session or started another.
                let mut state = client.borrow_mut();
                if state.ime_enabled != Some(true) || is_stale_ime_event(serial, state.ime_session)
                {
                    return;
                }
                let should_commit = state.ime_commits == serial;
                drop(state);
                if let Some(area) = window.get_ime_area() {
                    state = client.borrow_mut();
                    if set_ime_cursor_rectangle_after_done(
                        text_input,
                        &mut state.last_ime_cursor_rectangle,
                        area,
                        should_commit,
                    ) {
                        state.ime_commits = state.ime_commits.wrapping_add(1);
                    }
                }
            }
            _ => {}
        }
    }
}

fn utf8_byte_range_to_utf16_range(
    text: &str,
    cursor_begin: i32,
    cursor_end: i32,
) -> Option<Range<usize>> {
    let begin = usize::try_from(cursor_begin).ok()?;
    let end = usize::try_from(cursor_end).ok()?;
    if begin > end {
        return None;
    }
    let start_utf16 = text.get(..begin)?.encode_utf16().count();
    let end_utf16 = text.get(..end)?.encode_utf16().count();
    Some(start_utf16..end_utf16)
}

fn linux_button_to_gpui(button: u32) -> Option<MouseButton> {
    // These values are coming from <linux/input-event-codes.h>.
    const BTN_LEFT: u32 = 0x110;
    const BTN_RIGHT: u32 = 0x111;
    const BTN_MIDDLE: u32 = 0x112;
    const BTN_SIDE: u32 = 0x113;
    const BTN_EXTRA: u32 = 0x114;
    const BTN_FORWARD: u32 = 0x115;
    const BTN_BACK: u32 = 0x116;

    Some(match button {
        BTN_LEFT => MouseButton::Left,
        BTN_RIGHT => MouseButton::Right,
        BTN_MIDDLE => MouseButton::Middle,
        BTN_BACK | BTN_SIDE => MouseButton::Navigate(NavigationDirection::Back),
        BTN_FORWARD | BTN_EXTRA => MouseButton::Navigate(NavigationDirection::Forward),
        _ => return None,
    })
}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
enum PointerPressImeAction {
    ResetTextInput,
    CommitPreedit(String),
}

fn pointer_press_ime_action(
    composing: bool,
    has_text_input: bool,
    compose_state: Option<&mut xkb::compose::State>,
    pre_edit_text: &mut Option<String>,
) -> Option<PointerPressImeAction> {
    if let Some(compose) = compose_state {
        compose.reset();
    }
    if composing && has_text_input {
        Some(PointerPressImeAction::ResetTextInput)
    } else {
        pre_edit_text
            .take()
            .map(PointerPressImeAction::CommitPreedit)
    }
}

impl WaylandClientStatePtr {
    /// Leaves the composed text where it is, before a press of a button or a tap takes the cursor
    /// elsewhere.
    fn end_composition_on_press(&mut self) {
        let client = self.get_client();
        let mut state = client.borrow_mut();
        let Some(window) = state.keyboard_focused_window.clone() else {
            return;
        };
        let composing = state.composing;
        let has_text_input = state.text_input.is_some();
        let mut pre_edit_text = state.pre_edit_text.take();
        let action = pointer_press_ime_action(
            composing,
            has_text_input,
            state.compose_state.as_mut(),
            &mut pre_edit_text,
        );
        state.pre_edit_text = pre_edit_text;
        drop(state);
        match action {
            Some(PointerPressImeAction::ResetTextInput) => {
                // text_input_v3 don't have something like a reset function
                self.disable_ime();
                self.enable_ime();
                window.handle_ime(ImeInput::UnmarkText);
            }
            Some(PointerPressImeAction::CommitPreedit(text)) => {
                window.handle_ime(ImeInput::CommitOnPointerPress(text));
            }
            None => {}
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        this.mouse_event(event);
    }
}

impl WaylandClientStatePtr {
    fn pointer_event(&mut self, event: wl_pointer::Event) {
        if !matches!(
            event,
            wl_pointer::Event::Motion { .. } | wl_pointer::Event::Frame
        ) {
            self.send_pending_mouse_move();
        }
        let client = self.get_client();
        let mut state = client.borrow_mut();

        match event {
            wl_pointer::Event::Enter {
                serial,
                surface,
                surface_x,
                surface_y,
                ..
            } => {
                let position = point(px(surface_x as f32), px(surface_y as f32));
                state.serial_tracker.update(SerialKind::MouseEnter, serial);
                state.mouse_location = Some(position);
                state.click.clicks.held.clear();

                if let Some(window) = get_window(&mut state, &surface.id()) {
                    state.mouse_focused_window = Some(window.clone());

                    state.enter_token = None;
                    // A blocked window ignores the synthetic mouse move, and no Motion may follow.
                    if window.is_blocked() {
                        state.cursor_style = Some(CursorStyle::Arrow);
                    }
                    state.restore_cursor_after_hide();
                    if let Some(style) = state
                        .cursor_style
                        .or_else(|| state.tablets.active.as_ref().map(|_| CursorStyle::Arrow))
                    {
                        WaylandConnection::apply_cursor_style(&mut state, style);
                    }
                    let modifiers = state.modifiers;
                    drop(state);
                    window.set_hovered(true);
                    // No Motion follows Enter unless the pointer keeps moving, so synthesize
                    // a MouseMove to establish hover at the entry position.
                    window.handle_input(PlatformInput::MouseMove(MouseMoveEvent {
                        position,
                        pressed_button: None,
                        modifiers,
                    }));
                }
            }
            wl_pointer::Event::Leave { surface, .. } => {
                let drag_took_pointer = state.external_drag.as_mut().is_some_and(|drag| {
                    let started = !drag.pointer_left && drag.window.surface().id() == surface.id();
                    drag.pointer_left = true;
                    started
                });
                // The gesture can end after the pointer has left the surface it began on.
                if let Some(position) = state.mouse_location
                    && let Some((target, last_position)) = &mut state.pinch_target
                    && *target == surface.id()
                {
                    *last_position = position;
                }
                if let Some(focused_window) = state.mouse_focused_window.clone() {
                    let position = state.mouse_location.unwrap();
                    // This window won't hear when the fingers lift.
                    let modifiers = state.modifiers;
                    let scroll_cancel = state
                        .finger_scroll
                        .cancel(position, modifiers)
                        .filter(|(target, _)| *target == surface.id());
                    // Another window hears when they are released.
                    let has_keyboard = state
                        .keyboard_focused_window
                        .as_ref()
                        .is_some_and(|window| window.ptr_eq(&focused_window));
                    let modifiers = if has_keyboard {
                        state.modifiers
                    } else {
                        Modifiers::default()
                    };
                    let exit_pressed_button = (drag_took_pointer
                        && state.click.clicks.held.release(MouseButton::Left))
                    .then_some(MouseButton::Left);
                    // The compositor keeps an implicit grab until every button is released, so
                    // leaving with buttons held means a move, resize, popup, shortcut, or removed
                    // pointer took it away without sending releases.
                    let mouse_ups = state.click.clicks.cancel(modifiers);
                    let input = PlatformInput::MouseExited(MouseExitEvent {
                        position,
                        pressed_button: exit_pressed_button,
                        modifiers,
                    });
                    state.mouse_focused_window = None;
                    state.mouse_location = None;
                    state.cursor_hidden_window = None;

                    drop(state);
                    if let Some((_, scroll_cancel)) = scroll_cancel {
                        focused_window.handle_input(PlatformInput::Scroll(scroll_cancel));
                    }
                    for mouse_up in mouse_ups {
                        focused_window.handle_input(mouse_up);
                    }
                    focused_window.handle_input(input);
                    focused_window.set_hovered(false);
                }
            }
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                if state.mouse_focused_window.is_none() {
                    return;
                }
                state.mouse_location = Some(point(px(surface_x as f32), px(surface_y as f32)));
                state.restore_cursor_after_hide();

                if let Some(window) = state.mouse_focused_window.clone() {
                    if window.is_blocked() {
                        let default_style = CursorStyle::Arrow;
                        if state.cursor_style != Some(default_style) {
                            WaylandConnection::apply_cursor_style(&mut state, default_style);
                        }
                    }
                    if state
                        .keyboard_focused_window
                        .as_ref()
                        .is_some_and(|keyboard_window| window.ptr_eq(keyboard_window))
                    {
                        state.enter_token = None;
                    }
                    state.mouse_move_pending = true;
                }
            }
            wl_pointer::Event::Button {
                serial,
                time,
                button,
                state: WEnum::Value(button_state),
            } => {
                // Record presses only. Requests referencing this serial (popup grabs,
                // interactive moves) are declined when given a release serial.
                if button_state == wl_pointer::ButtonState::Pressed {
                    let focused_surface = state
                        .mouse_focused_window
                        .as_ref()
                        .map(|window| window.surface());
                    state.serial_tracker.update_with_focused_surface(
                        SerialKind::MousePress,
                        serial,
                        focused_surface,
                    );
                }
                let button = linux_button_to_gpui(button);
                let Some(button) = button else { return };
                if state.mouse_focused_window.is_none() {
                    return;
                }
                match button_state {
                    wl_pointer::ButtonState::Pressed => {
                        drop(state);
                        self.end_composition_on_press();
                        state = client.borrow_mut();

                        if let Some(window) = state.mouse_focused_window.clone() {
                            let position = state.mouse_location.unwrap();
                            let click_count = state.click.press(
                                window.handle().window_id(),
                                button,
                                position,
                                time,
                            );
                            let input = PlatformInput::MouseDown(MouseDownEvent {
                                button,
                                position,
                                modifiers: state.modifiers,
                                click_count,
                                first_mouse: state.enter_token.take().is_some(),
                            });
                            drop(state);
                            window.handle_input(input);
                        }
                    }
                    wl_pointer::ButtonState::Released => {
                        if let Some(window) = state.mouse_focused_window.clone() {
                            let input = PlatformInput::MouseUp(MouseUpEvent {
                                button,
                                position: state.mouse_location.unwrap(),
                                modifiers: state.modifiers,
                                click_count: state.click.clicks.release(button),
                            });
                            // The button was up before the compositor got the request for this
                            // drag. Mutter ignores the request then, without a `cancelled` event.
                            let refused_drag = state
                                .external_drag
                                .take_if(|drag| button == MouseButton::Left && !drag.pointer_left);
                            drop(state);
                            window.handle_input(input);
                            if let Some(ExternalDrag { source, window, .. }) = refused_drag {
                                source.destroy();
                                window.handle_input(PlatformInput::FileDrop(FileDropEvent::Ended));
                            }
                        }
                    }
                    _ => {}
                }
            }

            // Axis Events
            wl_pointer::Event::AxisSource {
                axis_source: WEnum::Value(axis_source),
            } => {
                state.axis_source = Some(axis_source);
            }
            wl_pointer::Event::Axis {
                axis: WEnum::Value(axis),
                value,
                ..
            } => {
                let axis = if state.modifiers.shift {
                    wl_pointer::Axis::HorizontalScroll
                } else {
                    axis
                };
                let axis_modifier = match axis {
                    wl_pointer::Axis::VerticalScroll => state.vertical_modifier,
                    wl_pointer::Axis::HorizontalScroll => state.horizontal_modifier,
                    _ => 1.0,
                };
                let scroll_delta = state
                    .continuous_scroll_delta
                    .get_or_insert(point(px(0.0), px(0.0)));
                let modifier = PIXELS_PER_UNIT;
                match axis {
                    wl_pointer::Axis::VerticalScroll => {
                        scroll_delta.y += px(value as f32 * modifier * axis_modifier);
                    }
                    wl_pointer::Axis::HorizontalScroll => {
                        scroll_delta.x += px(value as f32 * modifier * axis_modifier);
                    }
                    _ => unreachable!(),
                }
            }
            wl_pointer::Event::AxisStop { .. } => {
                state.axis_stopped = true;
            }
            wl_pointer::Event::AxisDiscrete {
                axis: WEnum::Value(axis),
                discrete,
            } => {
                let axis = if state.modifiers.shift {
                    wl_pointer::Axis::HorizontalScroll
                } else {
                    axis
                };
                let axis_modifier = match axis {
                    wl_pointer::Axis::VerticalScroll => state.vertical_modifier,
                    wl_pointer::Axis::HorizontalScroll => state.horizontal_modifier,
                    _ => 1.0,
                };

                let scroll_delta = state.discrete_scroll_delta.get_or_insert(point(0.0, 0.0));
                match axis {
                    wl_pointer::Axis::VerticalScroll => {
                        scroll_delta.y += discrete as f32 * axis_modifier * SCROLL_LINES;
                    }
                    wl_pointer::Axis::HorizontalScroll => {
                        scroll_delta.x += discrete as f32 * axis_modifier * SCROLL_LINES;
                    }
                    _ => unreachable!(),
                }
            }
            wl_pointer::Event::AxisValue120 {
                axis: WEnum::Value(axis),
                value120,
            } => {
                let axis = if state.modifiers.shift {
                    wl_pointer::Axis::HorizontalScroll
                } else {
                    axis
                };
                let axis_modifier = match axis {
                    wl_pointer::Axis::VerticalScroll => state.vertical_modifier,
                    wl_pointer::Axis::HorizontalScroll => state.horizontal_modifier,
                    _ => unreachable!(),
                };

                let scroll_delta = state.discrete_scroll_delta.get_or_insert(point(0.0, 0.0));
                let wheel_percent = value120 as f32 / 120.0;
                match axis {
                    wl_pointer::Axis::VerticalScroll => {
                        scroll_delta.y += wheel_percent * axis_modifier * SCROLL_LINES;
                    }
                    wl_pointer::Axis::HorizontalScroll => {
                        scroll_delta.x += wheel_percent * axis_modifier * SCROLL_LINES;
                    }
                    _ => unreachable!(),
                }
            }
            wl_pointer::Event::Frame => {
                let axis_source = state.axis_source.take();
                let stopped = std::mem::take(&mut state.axis_stopped);
                let delta = state.take_scroll_delta(axis_source);
                let Some((window, position)) =
                    state.mouse_focused_window.clone().zip(state.mouse_location)
                else {
                    return;
                };
                let modifiers = state.modifiers;
                let scroll = if axis_source == Some(AxisSource::Finger) {
                    state.finger_scroll.frame(
                        window.surface().id(),
                        delta,
                        stopped,
                        position,
                        modifiers,
                    )
                } else {
                    delta.map(|delta| ScrollEvent {
                        position,
                        delta,
                        modifiers,
                        touch_phase: TouchPhase::Moved,
                        source: ScrollSource::Pointer,
                    })
                };
                drop(state);
                if let Some(scroll) = scroll {
                    window.handle_input(PlatformInput::Scroll(scroll));
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<zwp_pointer_gestures_v1::ZwpPointerGesturesV1, ()> for WaylandClientStatePtr {
    fn event(
        _this: &mut Self,
        _: &zwp_pointer_gestures_v1::ZwpPointerGesturesV1,
        _: <zwp_pointer_gestures_v1::ZwpPointerGesturesV1 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        // The gesture manager doesn't generate events
    }
}

// The pointer axis events of a touchpad start when the fingers move. A list that still scrolls on
// from the last swipe has to stop as soon as they touch it.
impl Dispatch<zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1,
        event: <zwp_pointer_gesture_hold_v1::ZwpPointerGestureHoldV1 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let touch_phase = match event {
            zwp_pointer_gesture_hold_v1::Event::Begin { .. } => TouchPhase::Started,
            zwp_pointer_gesture_hold_v1::Event::End { cancelled: 0, .. } => TouchPhase::Ended,
            zwp_pointer_gesture_hold_v1::Event::End { .. } => TouchPhase::Cancelled,
            _ => return,
        };

        let client = this.get_client();
        let state = client.borrow();
        if let Some((window, position)) =
            state.mouse_focused_window.clone().zip(state.mouse_location)
        {
            let input = PlatformInput::Scroll(ScrollEvent {
                position,
                delta: ScrollDelta::Pixels(Point::default()),
                modifiers: state.modifiers,
                touch_phase,
                source: ScrollSource::Pointer,
            });
            drop(state);
            window.handle_input(input);
        }
    }
}

impl Dispatch<zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1, ()>
    for WaylandClientStatePtr
{
    fn event(
        this: &mut Self,
        _: &zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1,
        event: <zwp_pointer_gesture_pinch_v1::ZwpPointerGesturePinchV1 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        use gpui::{PinchEvent, Radians, degrees};

        this.send_pending_mouse_move();
        let client = this.get_client();
        let mut state = client.borrow_mut();

        if let zwp_pointer_gesture_pinch_v1::Event::Begin { surface, .. } = &event {
            state.pinch_target = Some((surface.id(), Point::default()));
        }
        let Some((surface_id, last_position)) = &state.pinch_target else {
            return;
        };
        let Some(window) = state.windows.get(surface_id).cloned() else {
            state.pinch_target = None;
            return;
        };
        let position = state
            .mouse_focused_window
            .as_ref()
            .filter(|focused| focused.ptr_eq(&window))
            .and(state.mouse_location)
            .unwrap_or(*last_position);
        if matches!(event, zwp_pointer_gesture_pinch_v1::Event::End { .. }) {
            state.pinch_target = None;
        }

        match event {
            zwp_pointer_gesture_pinch_v1::Event::Begin {
                serial: _,
                time: _,
                surface: _,
                fingers: _,
            } => {
                state.pinch_scale = 1.0;
                let input = PlatformInput::Pinch(PinchEvent {
                    position,
                    delta: 0.0,
                    rotation: Radians::default(),
                    modifiers: state.modifiers,
                    phase: TouchPhase::Started,
                });
                drop(state);
                window.handle_input(input);
            }
            zwp_pointer_gesture_pinch_v1::Event::Update {
                time: _,
                scale,
                rotation,
                ..
            } => {
                let new_absolute_scale = scale as f32;
                let previous_scale = state.pinch_scale;
                let zoom_delta = pinch_delta(previous_scale, new_absolute_scale);
                state.pinch_scale = new_absolute_scale;

                let input = PlatformInput::Pinch(PinchEvent {
                    position,
                    delta: zoom_delta,
                    // Degrees clockwise since the last event, unlike the scale.
                    rotation: degrees(rotation as f32),
                    modifiers: state.modifiers,
                    phase: TouchPhase::Moved,
                });
                drop(state);
                window.handle_input(input);
            }
            zwp_pointer_gesture_pinch_v1::Event::End {
                serial: _,
                time: _,
                cancelled,
            } => {
                state.pinch_scale = 1.0;
                let input = PlatformInput::Pinch(PinchEvent {
                    position,
                    delta: 0.0,
                    rotation: Radians::default(),
                    modifiers: state.modifiers,
                    phase: if cancelled == 0 {
                        TouchPhase::Ended
                    } else {
                        TouchPhase::Cancelled
                    },
                });
                drop(state);
                window.handle_input(input);
            }
            _ => {}
        }
    }
}

impl Dispatch<wp_fractional_scale_v1::WpFractionalScaleV1, ObjectId> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &wp_fractional_scale_v1::WpFractionalScaleV1,
        event: <wp_fractional_scale_v1::WpFractionalScaleV1 as Proxy>::Event,
        surface_id: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        this.dispatch_to_window(surface_id, |window| {
            window.handle_fractional_scale_event(event)
        });
    }
}

impl Dispatch<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1, ObjectId>
    for WaylandClientStatePtr
{
    fn event(
        this: &mut Self,
        _: &zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1,
        event: zxdg_toplevel_decoration_v1::Event,
        surface_id: &ObjectId,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        this.dispatch_to_window(surface_id, |window| {
            window.handle_toplevel_decoration_event(event)
        });
    }
}

impl Dispatch<wl_data_device::WlDataDevice, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &wl_data_device::WlDataDevice,
        mut event: wl_data_device::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        this.send_pending_mouse_move();
        let client = this.get_client();
        let mut state = client.borrow_mut();

        let mut content = DragContent::default();
        let mut has_files = false;
        // GPUI still has the text that comes back into the window that it was dragged out of.
        let returns = if let wl_data_device::Event::Enter { surface, .. } = &event {
            let drag = state.external_drag.as_ref();
            drag.is_some_and(|drag| drag.is_text && drag.window.surface() == *surface)
        } else {
            false
        };

        // A MIME announcement can also belong to the clipboard. Only drag enter
        // identifies the offer to accept and supplies its serial.
        if let wl_data_device::Event::Enter {
            serial,
            surface,
            id,
            ..
        } = &mut event
            && let Some(offer) = id
        {
            // A dialog also keeps files away from the window behind it.
            let is_blocked = state
                .windows
                .get(&surface.id())
                .is_some_and(|window| window.is_blocked());
            let accepted = state
                .windows
                .get(&surface.id())
                .filter(|_| !is_blocked)
                .map(|window| window.accepted_content())
                .unwrap_or_default();
            let types = DataOffer::drag_types(&state.data_offers, offer);
            if !is_blocked {
                content = DragContent::choose(types, None, accepted, |index| types[index].clone());
            }
            has_files = !is_blocked && DataOffer::offers_files(&state.data_offers, offer);
            if returns && !is_blocked {
                offer.accept(*serial, Some(TEXT_MIME_TYPES[0].to_owned()));
            } else if has_files {
                offer.accept(*serial, Some(FILE_LIST_MIME_TYPE.to_owned()));
            } else if let Some(mime_type) = content.first_type() {
                offer.accept(*serial, Some(mime_type.clone()));
            } else {
                state.data_offers.retain(|tracked| tracked.inner != *offer);
                offer.destroy();
                *id = None;
            }
        }

        match event {
            // Clipboard
            wl_data_device::Event::DataOffer { id: data_offer } => {
                if let Some(oldest) = push_offer(&mut state.data_offers, data_offer) {
                    oldest.destroy();
                }
            }
            wl_data_device::Event::Selection { id: data_offer } => {
                if let Some(offer) = data_offer {
                    let offer = state
                        .data_offers
                        .iter()
                        .find(|wrapper| wrapper.inner.id() == offer.id());
                    let offer = offer.cloned();
                    state.clipboard.set_offer(offer);
                } else {
                    state.clipboard.set_offer(None);
                }
            }

            // Drag and drop
            wl_data_device::Event::Enter {
                serial,
                surface,
                x,
                y,
                id: data_offer,
            } => {
                state.serial_tracker.update(SerialKind::DataDevice, serial);
                state.drag.phase = DragPhase::Idle;
                if let Some(data_offer) = data_offer {
                    remove_offer(&mut state.data_offers, &data_offer);
                    let Some(drag_window) = get_window(&mut state, &surface.id()) else {
                        data_offer.destroy();
                        return;
                    };

                    let position = Point::new(x.into(), y.into());
                    const ACTIONS: DndAction = DndAction::Copy;
                    data_offer.set_actions(ACTIONS, ACTIONS);
                    if !has_files && !returns {
                        state.drag.position = position;
                        let (window, event) =
                            state.drag.enter_content(data_offer, drag_window, content);
                        drop(state);
                        window.handle_input(PlatformInput::FileDrop(event));
                        return;
                    }

                    let read = state.drag.begin_uri_read(position);
                    let previous_drop = state.drag.previous_drop.clone();

                    let read_task = if returns {
                        None
                    } else {
                        let Some(pipe) = Pipe::new().log_err() else {
                            data_offer.destroy();
                            return;
                        };
                        data_offer.receive(FILE_LIST_MIME_TYPE.to_string(), unsafe {
                            BorrowedFd::borrow_raw(pipe.write.as_raw_fd())
                        });
                        let fd = pipe.read;
                        drop(pipe.write);

                        let executor = state
                            .common
                            .borrow()
                            .foreground_executor
                            .background_executor();
                        Some(executor.spawn(async {
                            // The next drop waits for this one, so the whole list has one deadline.
                            let buffer = read_fd_with_limit(
                                fd,
                                PIPE_READ_TIMEOUT,
                                ExternalContent::MAX_BYTES,
                                Instant::now() + TRANSFER_TIME,
                            )?;
                            let text = String::from_utf8(buffer)?;
                            anyhow::Ok(text)
                        }))
                    };

                    let this = this.clone();
                    let foreground = state.common.borrow().foreground_executor.clone();
                    foreground
                        .clone()
                        .spawn(async move {
                            // Читаем параллельно, но в GPUI активен лишь один перенос.
                            // Поэтому не посылаем следующий Entered до предыдущего Submit.
                            if let Some(previous) = previous_drop {
                                // При закрытии предыдущего окна ожидание также заканчивается.
                                let _ = previous.await;
                            }
                            let paths = if let Some(read_task) = read_task {
                                let file_list = match read_task.await {
                                    Ok(list) => list,
                                    Err(err) => {
                                        log::error!("error reading drag and drop pipe: {err:?}");
                                        String::new()
                                    }
                                };
                                // Prevent dropping text from other programs.
                                Some(gpui::ExternalPaths(paths_from_uri_list(&file_list)))
                                    .filter(|paths| !paths.paths().is_empty())
                            } else {
                                Some(gpui::ExternalPaths::default())
                            };
                            let Some(client) = this.0.upgrade() else {
                                data_offer.destroy();
                                return;
                            };
                            let mut state = client.borrow_mut();
                            let surface_id = surface.id();
                            let is_live =
                                |state: &WaylandClientState, target: &WaylandWindowStatePtr| {
                                    state
                                        .windows
                                        .get(&surface_id)
                                        .is_some_and(|window| window.ptr_eq(target))
                                };
                            let paths = paths.filter(|_| {
                                is_live(&state, &drag_window) && !drag_window.is_blocked()
                            });
                            if paths.is_none()
                                && !content.is_empty()
                                && is_live(&state, &drag_window)
                                && !drag_window.is_blocked()
                            {
                                let drag = state.drag.enter_content_after_read(
                                    &read,
                                    data_offer,
                                    drag_window,
                                    content,
                                );
                                drop(state);
                                match drag {
                                    Some(ContentDrag::Entered(window, event)) => {
                                        window.handle_input(PlatformInput::FileDrop(event));
                                    }
                                    Some(ContentDrag::Dropped(dropped)) => {
                                        let done = read.delivered.take();
                                        this.read_content(dropped, done, &foreground);
                                    }
                                    None => {}
                                }
                                if let Some(done) = read.delivered.take() {
                                    let _ = done.send(());
                                }
                                return;
                            }
                            let files =
                                state
                                    .drag
                                    .complete_uri_read(&read, data_offer, drag_window, paths);
                            drop(state);
                            if let Some((window, files)) = files {
                                files.dispatch(|event| {
                                    if !is_live(&client.borrow(), &window) {
                                        return false;
                                    }
                                    let blocked = window.is_blocked();
                                    dispatch_drop_input(
                                        &client,
                                        &window,
                                        PlatformInput::FileDrop(event),
                                    );
                                    !blocked
                                });
                            }
                            if let Some(done) = read.delivered.take() {
                                // Если новых переносов нет, ждать сигнал уже некому.
                                let _ = done.send(());
                            }
                        })
                        .detach();
                }
            }
            wl_data_device::Event::Motion { x, y, .. } => {
                let input = state.drag.handle_motion(Point::new(x.into(), y.into()));
                drop(state);
                if let Some((drag_window, input)) = input {
                    drag_window.handle_input(input);
                }
            }
            wl_data_device::Event::Leave => {
                let input = state.drag.handle_leave();
                drop(state);
                if let Some((drag_window, input)) = input {
                    drag_window.handle_input(input);
                }
            }
            wl_data_device::Event::Drop => {
                if let Some((dropped, delivered)) = state.drag.take_dropped_content() {
                    let executor = state.common.borrow().foreground_executor.clone();
                    drop(state);
                    this.read_content(dropped, Some(delivered), &executor);
                    return;
                }
                let input = state.drag.handle_drop();
                drop(state);
                if let Some((drag_window, input)) = input {
                    dispatch_drop_input(&client, &drag_window, input);
                }
            }
            _ => {}
        }
    }

    event_created_child!(WaylandClientStatePtr, wl_data_device::WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (wl_data_offer::WlDataOffer, ()),
    ]);
}

struct DropTargetGuard {
    client: Rc<RefCell<WaylandClientState>>,
    previous: Option<ObjectId>,
}

impl Drop for DropTargetGuard {
    fn drop(&mut self) {
        self.client.borrow_mut().drop_target = self.previous.take();
    }
}

impl ContentDrop {
    /// Asks for all types at once and reads them in the background. The window gets the returned
    /// events.
    fn read(
        data_offer: &wl_data_offer::WlDataOffer,
        content: DragContent<String>,
        position: Point<Pixels>,
        executor: &BackgroundExecutor,
    ) -> Task<Vec<FileDropEvent>> {
        let request = |mime_type: String| {
            let pipe = Pipe::new().log_err()?;
            // SAFETY: The write end stays open through the receive request.
            data_offer.receive(mime_type, unsafe {
                BorrowedFd::borrow_raw(pipe.write.as_raw_fd())
            });
            Some(pipe.read)
        };
        match content {
            DragContent::Entries(entries) => {
                let entries = entries.into_iter();
                let pipes: Vec<_> = entries
                    .filter_map(|(mime_type, format)| Some((request(mime_type)?, format)))
                    .collect();
                let deadline = Instant::now() + CONTENT_READ_TIME;
                executor.spawn(async move {
                    let entries = pipes.into_iter().filter_map(|(pipe, format)| {
                        let bytes = read_fd_with_limit(
                            pipe,
                            PIPE_READ_TIMEOUT,
                            ExternalContent::MAX_BYTES,
                            deadline,
                        );
                        format.entry(bytes.log_err()?)
                    });
                    deliver_entries(entries.collect(), position)
                })
            }
            DragContent::File(files, sources) => {
                let pipe = sources
                    .into_iter()
                    .next()
                    .and_then(|(mime_type, _)| request(mime_type));
                executor.spawn(async move {
                    let written = pipe
                        .context("no pipe")
                        .and_then(|pipe| write_promised_file(pipe, &files));
                    match written.log_err() {
                        Some(()) => files.deliver(position),
                        None => vec![FileDropEvent::Exited],
                    }
                })
            }
        }
    }
}

fn write_promised_file(pipe: FileDescriptor, files: &PromisedFiles) -> anyhow::Result<()> {
    files.create_folder()?;
    let mut file = files.create_file(0)?.context("the file has no name")?;
    let deadline = Instant::now() + FILE_READ_TIME;
    copy_fd(pipe, &mut file, PIPE_READ_TIMEOUT, u64::MAX, deadline)?;
    // A source that can't deliver the file closes the pipe too.
    anyhow::ensure!(!file.is_empty(), "the source sent nothing");
    Ok(())
}

impl WaylandClientStatePtr {
    /// Reads the content away from the window's thread, because a source can take its time.
    fn read_content(
        &self,
        dropped: ContentDrop,
        delivered: Option<oneshot::Sender<()>>,
        executor: &ForegroundExecutor,
    ) {
        let ContentDrop {
            data_offer,
            window,
            position,
            content,
        } = dropped;
        let executor_for_read = executor.background_executor();
        let read = ContentDrop::read(&data_offer, content, position, &executor_for_read);
        let this = self.clone();
        executor
            .spawn(async move {
                this.deliver_content(data_offer, window, read.await);
                if let Some(delivered) = delivered {
                    let _ = delivered.send(());
                }
            })
            .detach();
    }

    /// Announces dropped content to its window, or the end of the drag if the source sent nothing.
    fn deliver_content(
        &self,
        data_offer: wl_data_offer::WlDataOffer,
        window: WaylandWindowStatePtr,
        mut events: Vec<FileDropEvent>,
    ) {
        let client = self.0.upgrade();
        if let Some(client) = client
            && client
                .borrow()
                .windows
                .get(&window.surface().id())
                .is_some_and(|live| live.ptr_eq(&window))
        {
            if window.is_blocked() {
                events = vec![FileDropEvent::Exited];
            }
            let has_content = has_delivered(&events);
            for event in events {
                dispatch_drop_input(&client, &window, PlatformInput::FileDrop(event));
            }
            if has_content {
                data_offer.finish();
            }
        }
        data_offer.destroy();
    }
}

fn dispatch_drop_input(
    client: &Rc<RefCell<WaylandClientState>>,
    window: &WaylandWindowStatePtr,
    input: PlatformInput,
) {
    let _guard = matches!(
        input,
        PlatformInput::FileDrop(
            FileDropEvent::Submit { .. }
                | FileDropEvent::ContentSubmit { .. }
                | FileDropEvent::PromiseSubmit { .. }
        )
    )
    .then(|| {
        let surface_id = window.surface().id();
        let previous = client.borrow_mut().drop_target.replace(surface_id);
        DropTargetGuard {
            client: client.clone(),
            previous,
        }
    });
    window.handle_input(input);
}

impl Dispatch<wl_data_offer::WlDataOffer, ()> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        data_offer: &wl_data_offer::WlDataOffer,
        event: wl_data_offer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();

        if let wl_data_offer::Event::Offer { mime_type } = event
            && let Some(offer) = state
                .data_offers
                .iter_mut()
                .find(|wrapper| wrapper.inner.id() == data_offer.id())
        {
            offer.add_mime_type(mime_type);
        }
    }
}

impl Dispatch<WlCallback, super::clipboard::RetiredSource> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        _: &WlCallback,
        _: wl_callback::Event,
        previous: &super::clipboard::RetiredSource,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        this.get_client()
            .borrow_mut()
            .clipboard
            .retire_source(&previous.0);
    }
}

impl Dispatch<wl_data_source::WlDataSource, DataSourceKind> for WaylandClientStatePtr {
    fn event(
        this: &mut Self,
        data_source: &wl_data_source::WlDataSource,
        event: wl_data_source::Event,
        kind: &DataSourceKind,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();

        match (kind, event) {
            (DataSourceKind::Clipboard, wl_data_source::Event::Send { mime_type, fd }) => {
                state.clipboard.send(&data_source.id(), mime_type, fd);
            }
            (DataSourceKind::Clipboard, wl_data_source::Event::Cancelled) => {
                state.clipboard.cancel_source(&data_source.id());
                data_source.destroy();
            }
            (DataSourceKind::Drag(offer), wl_data_source::Event::Send { mime_type, fd }) => {
                if let Some((_, data)) = offer.iter().find(|(offered, _)| *offered == mime_type) {
                    state.clipboard.send_bytes(fd, data.to_vec());
                }
            }
            (
                DataSourceKind::Drag(_),
                wl_data_source::Event::DndFinished | wl_data_source::Event::Cancelled,
            ) => {
                data_source.destroy();
                // The target of an earlier drag can finish after the next drag began.
                let Some(external_drag) = state
                    .external_drag
                    .take_if(|drag| drag.source == *data_source)
                else {
                    return;
                };

                let input = PlatformInput::FileDrop(FileDropEvent::Ended);
                drop(state);
                external_drag.window.handle_input(input);
            }
            _ => {}
        }
    }
}

impl Dispatch<zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1, ()>
    for WaylandClientStatePtr
{
    fn event(
        this: &mut Self,
        _: &zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1,
        event: zwp_primary_selection_device_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();

        match event {
            zwp_primary_selection_device_v1::Event::DataOffer { offer } => {
                let old_offer = state.primary_data_offer.replace(DataOffer::new(offer));
                if let Some(old_offer) = old_offer {
                    old_offer.inner.destroy();
                }
            }
            zwp_primary_selection_device_v1::Event::Selection { id: data_offer } => {
                if data_offer.is_some() {
                    let offer = state.primary_data_offer.clone();
                    state.clipboard.set_primary_offer(offer);
                } else {
                    state.clipboard.set_primary_offer(None);
                }
            }
            _ => {}
        }
    }

    event_created_child!(WaylandClientStatePtr, zwp_primary_selection_device_v1::ZwpPrimarySelectionDeviceV1, [
        zwp_primary_selection_device_v1::EVT_DATA_OFFER_OPCODE => (zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1, ()),
    ]);
}

impl Dispatch<zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1, ()>
    for WaylandClientStatePtr
{
    fn event(
        this: &mut Self,
        _data_offer: &zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1,
        event: zwp_primary_selection_offer_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();

        if let zwp_primary_selection_offer_v1::Event::Offer { mime_type } = event
            && let Some(offer) = state.primary_data_offer.as_mut()
        {
            offer.add_mime_type(mime_type);
        }
    }
}

impl Dispatch<zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1, ()>
    for WaylandClientStatePtr
{
    fn event(
        this: &mut Self,
        selection_source: &zwp_primary_selection_source_v1::ZwpPrimarySelectionSourceV1,
        event: zwp_primary_selection_source_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let client = this.get_client();
        let mut state = client.borrow_mut();

        match event {
            zwp_primary_selection_source_v1::Event::Send { mime_type, fd } => {
                state.clipboard.send_primary(mime_type, fd);
            }
            zwp_primary_selection_source_v1::Event::Cancelled => {
                state
                    .clipboard
                    .cancel_primary_source(&selection_source.id());
                selection_source.destroy();
            }
            _ => {}
        }
    }
}

impl Dispatch<XdgWmDialogV1, ()> for WaylandClientStatePtr {
    fn event(
        _: &mut Self,
        _: &XdgWmDialogV1,
        _: <XdgWmDialogV1 as Proxy>::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<XdgDialogV1, ()> for WaylandClientStatePtr {
    fn event(
        _state: &mut Self,
        _proxy: &XdgDialogV1,
        _event: <XdgDialogV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qhandle: &QueueHandle<Self>,
    ) {
    }
}

#[cfg(test)]
pub(super) mod test_client;

#[cfg(test)]
mod tests {
    use gpui::{
        App, Empty, FileDragPaths, FrameRequestSource, InputHandler, PlatformInputHandler,
        TestAppContext, UTF16Selection, Window,
    };
    use std::{
        cell::Cell,
        fs::OpenOptions,
        io::{Read as _, Write as _},
    };

    use super::{
        test_client::{FIRST_SEAT, RegistryEvent, TestClient},
        *,
    };
    use crate::linux::{keyboard::tests::TextField, platform::file_uri_list};
    use uuid::Uuid;

    #[test]
    fn stale_ime_events_precede_the_session() {
        assert!(is_stale_ime_event(3, 4));
        assert!(!is_stale_ime_event(4, 4));
        assert!(!is_stale_ime_event(5, 4));
        assert!(is_stale_ime_event(u32::MAX, 0));
        assert!(!is_stale_ime_event(0, u32::MAX));
    }

    #[test]
    fn ime_cursor_rectangle_covers_fractional_bounds() {
        let bounds = Bounds::new(point(px(10.6), px(20.4)), size(px(1.0), px(17.2)));
        assert!(
            ImeCursorRectangle::from(bounds)
                == ImeCursorRectangle {
                    x: 10,
                    y: 20,
                    width: 1,
                    height: 18
                }
        );
    }

    #[test]
    fn ascii_ranges_map_one_to_one() {
        assert_eq!(utf8_byte_range_to_utf16_range("abc", 1, 2), Some(1..2));
        assert_eq!(utf8_byte_range_to_utf16_range("abc", 0, 3), Some(0..3));
    }

    #[test]
    fn empty_range_is_a_plain_cursor() {
        assert_eq!(utf8_byte_range_to_utf16_range("abc", 0, 0), Some(0..0));
        assert_eq!(utf8_byte_range_to_utf16_range("abc", 3, 3), Some(3..3));
        assert_eq!(utf8_byte_range_to_utf16_range("", 0, 0), Some(0..0));
    }

    #[test]
    fn bmp_multibyte_chars_count_as_one_utf16_unit() {
        assert_eq!(utf8_byte_range_to_utf16_range("çğ", 2, 4), Some(1..2));
        assert_eq!(utf8_byte_range_to_utf16_range("çğ", 0, 4), Some(0..2));
        assert_eq!(utf8_byte_range_to_utf16_range("日本語", 3, 6), Some(1..2));
        assert_eq!(utf8_byte_range_to_utf16_range("日本語", 0, 9), Some(0..3));
    }

    #[test]
    fn mixed_ascii_and_multibyte_offsets_are_converted() {
        assert_eq!(utf8_byte_range_to_utf16_range("aあb", 1, 4), Some(1..2));
        assert_eq!(utf8_byte_range_to_utf16_range("aあb", 4, 5), Some(2..3));
    }

    #[test]
    fn surrogate_pairs_count_as_two_utf16_units() {
        assert_eq!(utf8_byte_range_to_utf16_range("a😀b", 1, 5), Some(1..3));
        assert_eq!(utf8_byte_range_to_utf16_range("a😀b", 5, 6), Some(3..4));
        assert_eq!(utf8_byte_range_to_utf16_range("a😀b", 0, 6), Some(0..4));
    }

    #[test]
    fn offset_inside_a_char_is_rejected() {
        assert_eq!(utf8_byte_range_to_utf16_range("çğ", 1, 2), None);
        assert_eq!(utf8_byte_range_to_utf16_range("日本", 1, 3), None);
        assert_eq!(utf8_byte_range_to_utf16_range("日本", 0, 2), None);
        assert_eq!(utf8_byte_range_to_utf16_range("😀", 0, 2), None);
    }

    #[test]
    fn negative_offsets_are_rejected() {
        assert_eq!(utf8_byte_range_to_utf16_range("abc", -1, -1), None);
        assert_eq!(utf8_byte_range_to_utf16_range("abc", -1, 2), None);
        assert_eq!(utf8_byte_range_to_utf16_range("abc", 0, -1), None);
    }

    #[test]
    fn inverted_range_is_rejected() {
        assert_eq!(utf8_byte_range_to_utf16_range("abc", 2, 1), None);
    }

    #[test]
    fn out_of_bounds_offsets_are_rejected() {
        assert_eq!(utf8_byte_range_to_utf16_range("abc", 0, 4), None);
        assert_eq!(utf8_byte_range_to_utf16_range("abc", 4, 4), None);
        assert_eq!(utf8_byte_range_to_utf16_range("", 0, 1), None);
    }

    #[test]
    fn pointer_press_ime_action_resets_compose_and_preserves_preedit() {
        let context = new_xkb_context().expect("test xkb context");
        let table = xkb::compose::Table::new_from_buffer(
            &context,
            r#"<Multi_key> <a> <e> : "æ" ae
<dead_acute> <e> : "é" eacute
"#,
            "C",
            xkb::compose::FORMAT_TEXT_V1,
            xkb::compose::COMPILE_NO_FLAGS,
        )
        .expect("test compose table");

        let mut compose = xkb::compose::State::new(&table, xkb::compose::STATE_NO_FLAGS);
        compose.feed(xkb::Keysym::Multi_key);
        assert_eq!(compose.status(), xkb::compose::Status::Composing);
        let mut preedit = None;
        assert_eq!(
            pointer_press_ime_action(false, false, Some(&mut compose), &mut preedit),
            None
        );
        assert_eq!(compose.status(), xkb::compose::Status::Nothing);
        compose.feed(xkb::Keysym::a);
        compose.feed(xkb::Keysym::e);
        assert_eq!(compose.status(), xkb::compose::Status::Nothing);
        assert_eq!(compose.utf8(), None);

        let mut compose = xkb::compose::State::new(&table, xkb::compose::STATE_NO_FLAGS);
        compose.feed(xkb::Keysym::dead_acute);
        let mut preedit = Some("´".to_owned());
        assert_eq!(
            pointer_press_ime_action(false, false, Some(&mut compose), &mut preedit),
            Some(PointerPressImeAction::CommitPreedit("´".to_owned()))
        );
        assert_eq!(preedit, None);
        assert_eq!(compose.status(), xkb::compose::Status::Nothing);

        let mut compose = xkb::compose::State::new(&table, xkb::compose::STATE_NO_FLAGS);
        compose.feed(xkb::Keysym::Multi_key);
        let mut preedit = None;
        assert_eq!(
            pointer_press_ime_action(true, true, Some(&mut compose), &mut preedit),
            Some(PointerPressImeAction::ResetTextInput)
        );
        assert_eq!(compose.status(), xkb::compose::Status::Nothing);
    }

    #[test]
    fn a_connection_that_libwayland_gave_up_ends_the_event_loop() {
        let mut client = TestClient::connect();
        let mut window = client.open_window();
        client.with_busy_compositor(|| {
            for _ in 0..2000 {
                window.set_title(&"title".repeat(200));
            }
        });

        let seat = client.state().wl_seat.id().protocol_id();
        let capabilities = wl_seat::Capability::Keyboard.bits();
        client.queue(seat, wl_seat::EVT_CAPABILITIES_OPCODE, &[capabilities]);
        let ended = (0..3).any(|_| client.try_dispatch().is_err());
        // Since version 1.23, libwayland keeps all requests for later, so the event arrives.
        assert!(ended || client.state().wl_keyboard.is_some());
    }

    #[test]
    fn rejects_required_globals_below_supported_versions() {
        assert!(wl_seat_version(4).is_err());
        assert!(wl_output_version(1).is_err());
        assert_eq!(wl_seat_version(5).expect("minimum seat version"), 5);
        // Older clients are not told about the keys that the compositor repeats.
        assert_eq!(wl_seat_version(10).expect("latest seat version"), 10);
        assert_eq!(wl_output_version(2).expect("minimum output version"), 2);
    }

    #[test]
    fn a_window_after_a_failed_one_prefers_the_gpu_of_the_compositor() {
        let client = TestClient::connect();
        client.wayland.0.borrow_mut().compositor_gpu = Some(CompositorGpuHint {
            vendor_id: 0x8086,
            device_id: 0x46a6,
        });

        // Without layer shell support, an application opens an ordinary window instead.
        let layer_shell = client.wayland.open_window(
            gpui::WindowHandle::<gpui::EmptyView>::new(1.into()).into(),
            WindowParams {
                window_bounds: gpui::WindowBounds::Windowed(Bounds::default()),
                titlebar: None,
                kind: WindowKind::LayerShell(Default::default()),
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
            },
        );
        assert!(layer_shell.is_err());
        let hint = client.state().compositor_gpu;
        assert_eq!(hint.map(|gpu| gpu.device_id), Some(0x46a6));
    }

    #[test]
    fn input_devices_follow_the_seat_capabilities() {
        use wl_seat::Capability;

        let client = TestClient::connect();
        let seat = client.state().wl_seat.clone();
        let devices_with = |capabilities| {
            client.send(
                &seat,
                wl_seat::Event::Capabilities {
                    capabilities: WEnum::Value(capabilities),
                },
            );
            let state = client.state();
            (
                state.wl_keyboard.as_ref().map(Proxy::id),
                state.wl_pointer.as_ref().map(Proxy::id),
            )
        };

        let (keyboard, pointer) = devices_with(Capability::Keyboard | Capability::Pointer);
        assert!(keyboard.is_some() && pointer.is_some());
        // A touchscreen was plugged in. The other devices stay as they are.
        assert_eq!(
            devices_with(Capability::Keyboard | Capability::Pointer | Capability::Touch),
            (keyboard.clone(), pointer)
        );
        assert_eq!(devices_with(Capability::Keyboard), (keyboard, None));
        assert_eq!(devices_with(Capability::empty()), (None, None));
    }

    #[test]
    fn an_extra_seat_does_not_replace_the_one_in_use() {
        // The seats differ in their version, which tells which one the client listens to.
        const EXTRA_SEAT: RegistryEvent = RegistryEvent::Global(100, "wl_seat", 6);
        const REMOVE_FIRST_SEAT: RegistryEvent = RegistryEvent::GlobalRemove(FIRST_SEAT);

        for (at_start, later, version) in [
            (&[][..], &[][..], 7),
            (&[EXTRA_SEAT], &[], 7),
            (&[], &[EXTRA_SEAT], 7),
            // Without the first seat, the other one takes over.
            (&[EXTRA_SEAT], &[REMOVE_FIRST_SEAT], 6),
            (&[], &[REMOVE_FIRST_SEAT, EXTRA_SEAT], 6),
        ] {
            let client = TestClient::connect_with(at_start, later);
            assert_eq!(
                client.state().wl_seat.version(),
                version,
                "at start: {at_start:?}, later: {later:?}"
            );
        }
    }

    #[test]
    fn a_removed_seat_takes_its_pointer_off_the_window() {
        let mut client = TestClient::connect();
        let window = client.open_window();
        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Pointer),
            },
        );
        let pointer = client.state().wl_pointer.clone().expect("a pointer");
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 10.0,
                surface_y: 10.0,
            },
        );
        assert!(window.is_hovered());

        remove_first_seat(&mut client);
        assert!(!window.is_hovered());
        assert!(client.state().wl_pointer.is_none());
        client.wayland.set_cursor_style(CursorStyle::PointingHand);
    }

    #[test]
    fn the_last_move_of_a_removed_pointer_can_change_the_cursor() {
        let mut client = TestClient::connect();
        let window = client.open_window();
        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Pointer),
            },
        );
        let pointer = client.state().wl_pointer.clone().expect("a pointer");
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 10.0,
                surface_y: 10.0,
            },
        );
        let inputs = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let inputs = inputs.clone();
            let state = Rc::downgrade(&client.wayland.0);
            move |input| {
                let (kind, position) = match input {
                    PlatformInput::MouseMove(event) => {
                        let state = state.upgrade().expect("client");
                        WaylandConnection::apply_cursor_style(
                            &mut state.borrow_mut(),
                            CursorStyle::PointingHand,
                        );
                        ("move", event.position)
                    }
                    PlatformInput::MouseExited(event) => ("exit", event.position),
                    _ => return Default::default(),
                };
                inputs.borrow_mut().push((kind, f32::from(position.x)));
                Default::default()
            }
        }));

        // The mouse is unplugged while the app is busy, so the client finds both events together.
        client.queue(
            pointer.id().protocol_id(),
            wl_pointer::EVT_MOTION_OPCODE,
            &[0, 30 << 8, 10 << 8],
        );
        client.queue(
            seat.id().protocol_id(),
            wl_seat::EVT_CAPABILITIES_OPCODE,
            &[wl_seat::Capability::empty().bits()],
        );
        client.dispatch();
        assert_eq!(inputs.take(), [("move", 30.), ("exit", 30.)]);
        assert!(!window.is_hovered());
    }

    #[test]
    fn removing_a_seat_clears_its_keyboard_focus() {
        let mut client = TestClient::connect_with(&[RegistryEvent::Global(100, "wl_seat", 7)], &[]);
        let first = client.open_window();
        let second = client.open_window();
        let first_activation = Rc::new(RefCell::new(Vec::new()));
        first.on_active_status_change(Box::new({
            let first_activation = first_activation.clone();
            let state = Rc::downgrade(&client.wayland.0);
            move |active| {
                let state = state.upgrade().expect("клиент Wayland");
                assert_eq!(state.borrow().keyboard_focused_window.is_some(), active);
                first_activation.borrow_mut().push(active);
            }
        }));

        let focus = |client: &TestClient, window: &WaylandWindow, serial| {
            let keyboard = client.enable_keyboard();
            client.send(
                &keyboard,
                wl_keyboard::Event::Enter {
                    serial,
                    surface: window.0.surface(),
                    keys: Vec::new(),
                },
            );
            client.send(
                &keyboard,
                wl_keyboard::Event::Modifiers {
                    serial,
                    mods_depressed: 0,
                    mods_latched: 0,
                    mods_locked: 0,
                    group: 0,
                },
            );
            keyboard
        };

        let old_keyboard = focus(&client, &first, 1);
        assert_eq!(*first_activation.borrow(), [true]);
        assert_eq!(client.wayland.active_window(), Some(first.0.handle()));
        assert!(first.is_active());
        assert!(!second.is_active());

        remove_first_seat(&mut client);
        assert_eq!(*first_activation.borrow(), [true, false]);
        assert!(client.wayland.active_window().is_none());
        assert!(!first.is_active());

        let new_keyboard = focus(&client, &second, 2);
        assert_ne!(old_keyboard, new_keyboard);
        client.send(
            &old_keyboard,
            wl_keyboard::Event::Enter {
                serial: 3,
                surface: first.0.surface(),
                keys: Vec::new(),
            },
        );
        assert_eq!(client.wayland.active_window(), Some(second.0.handle()));
        client.send(
            &old_keyboard,
            wl_keyboard::Event::Leave {
                serial: 4,
                surface: second.0.surface(),
            },
        );
        assert_eq!(*first_activation.borrow(), [true, false]);
        assert_eq!(client.wayland.active_window(), Some(second.0.handle()));
        assert!(!first.is_active());
        assert!(second.is_active());
    }

    #[test]
    fn a_window_activates_with_the_token_of_a_clicked_notification() {
        let globals = &[RegistryEvent::Global(100, "xdg_activation_v1", 1)];
        let client = TestClient::connect_with(globals, &[]);
        let window = client.open_window();
        let surface = window.0.surface().id().protocol_id();
        let activation = client.state().globals.activation.clone();
        let activation = activation.expect("xdg-activation").id().protocol_id();
        let activated = || client.requests(activation, xdg_activation_v1::REQ_ACTIVATE_OPCODE);
        let asked = || {
            let opcode = xdg_activation_v1::REQ_GET_ACTIVATION_TOKEN_OPCODE;
            client.requests(activation, opcode).len()
        };

        let common = client.state().common.clone();
        let notifications = &common.borrow().system_notifications;
        notifications.set_activation_token("abc");
        window.activate();
        // The length of the text with its NUL byte, and the text.
        let token = [4, u32::from_ne_bytes(*b"abc\0")];
        assert_eq!(activated(), [[token[0], token[1], surface]]);
        assert_eq!(asked(), 0);

        // Each token is for one window. Without one, the window asks the compositor.
        window.activate();
        assert_eq!(activated().len(), 1);
        assert_eq!(asked(), 1);
    }

    #[test]
    fn app_activate_raises_the_last_focused_toplevel_and_uses_notification_tokens() {
        let globals = &[RegistryEvent::Global(100, "xdg_activation_v1", 1)];
        let client = TestClient::connect_with(globals, &[]);
        let keyboard = client.enable_keyboard();
        let first = client.open_window();
        let second = client.open_window();
        let first_surface = first.0.surface().id().protocol_id();
        let activation = client
            .state()
            .globals
            .activation
            .clone()
            .expect("xdg-activation")
            .id()
            .protocol_id();
        let activated = || client.requests(activation, xdg_activation_v1::REQ_ACTIVATE_OPCODE);
        let asked = || {
            client
                .requests(
                    activation,
                    xdg_activation_v1::REQ_GET_ACTIVATION_TOKEN_OPCODE,
                )
                .len()
        };

        assert_eq!(
            client.wayland.window_stack(),
            Some(vec![second.0.handle(), first.0.handle()])
        );

        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: first.0.surface(),
                keys: Vec::new(),
            },
        );
        assert_eq!(
            client.wayland.window_stack(),
            Some(vec![first.0.handle(), second.0.handle()])
        );

        let common = client.state().common.clone();
        common
            .borrow()
            .system_notifications
            .set_activation_token("tok");

        // While one of our windows has focus, activating the app does nothing and keeps the token.
        client.wayland.activate();
        assert!(activated().is_empty());
        assert_eq!(asked(), 0);

        client.send(
            &keyboard,
            wl_keyboard::Event::Leave {
                serial: 2,
                surface: first.0.surface(),
            },
        );
        assert_eq!(client.wayland.active_window(), None);

        client.wayland.activate();
        let token = [4, u32::from_ne_bytes(*b"tok\0")];
        assert_eq!(activated(), [[token[0], token[1], first_surface]]);
        assert_eq!(asked(), 0);

        // Without a notification token, activating the app asks the compositor for one.
        client.wayland.activate();
        assert_eq!(activated().len(), 1);
        assert_eq!(asked(), 1);
    }

    #[test]
    fn app_activate_skips_popups_layer_shells_and_closed_windows() {
        let globals = &[
            RegistryEvent::Global(100, "xdg_activation_v1", 1),
            RegistryEvent::Global(101, "zwlr_layer_shell_v1", 4),
        ];
        let client = TestClient::connect_with(globals, &[]);
        let keyboard = client.enable_keyboard();
        let first = client.open_window();
        let second = client.open_window();
        let first_surface = first.0.surface().id().protocol_id();
        let second_surface = second.0.surface().id().protocol_id();
        let popup = client.open_popup(&first, false).expect("popup");
        let layer = client.open_window_of_kind(WindowKind::LayerShell(Default::default()), None);
        let activation = client
            .state()
            .globals
            .activation
            .clone()
            .expect("xdg-activation")
            .id()
            .protocol_id();
        let activated = || client.requests(activation, xdg_activation_v1::REQ_ACTIVATE_OPCODE);
        let common = client.state().common.clone();

        // Focusing a popup keeps its parent toplevel ahead of older windows.
        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: popup.0.surface(),
                keys: Vec::new(),
            },
        );
        assert_eq!(
            client.wayland.window_stack(),
            Some(vec![
                popup.0.handle(),
                first.0.handle(),
                layer.0.handle(),
                second.0.handle(),
            ])
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::Leave {
                serial: 2,
                surface: popup.0.surface(),
            },
        );

        common
            .borrow()
            .system_notifications
            .set_activation_token("one");
        client.wayland.activate();
        let one = [4, u32::from_ne_bytes(*b"one\0")];
        assert_eq!(activated(), [[one[0], one[1], first_surface]]);

        // Closing the topmost toplevel falls back to the remaining toplevel, skipping layer-shell.
        drop(popup);
        drop(first);
        assert_eq!(
            client.wayland.window_stack(),
            Some(vec![layer.0.handle(), second.0.handle()])
        );

        common
            .borrow()
            .system_notifications
            .set_activation_token("two");
        client.wayland.activate();
        let two = [4, u32::from_ne_bytes(*b"two\0")];
        assert_eq!(
            activated(),
            [
                [one[0], one[1], first_surface],
                [two[0], two[1], second_surface]
            ]
        );
    }

    #[test]
    fn app_activate_during_file_drop_targets_the_dropped_window() {
        let globals = &[RegistryEvent::Global(100, "xdg_activation_v1", 1)];
        let client = TestClient::connect_with(globals, &[]);
        let keyboard = client.enable_keyboard();
        let first = client.open_window();
        let second = client.open_window();
        let second_surface = second.0.surface().id().protocol_id();
        let activation = client
            .state()
            .globals
            .activation
            .clone()
            .expect("xdg-activation")
            .id()
            .protocol_id();
        let activated = || client.requests(activation, xdg_activation_v1::REQ_ACTIVATE_OPCODE);
        let asked = || {
            client
                .requests(
                    activation,
                    xdg_activation_v1::REQ_GET_ACTIVATION_TOKEN_OPCODE,
                )
                .len()
        };

        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: first.0.surface(),
                keys: Vec::new(),
            },
        );

        let attach_submit_activator = |window: &WaylandWindow| {
            let state = Rc::downgrade(&client.wayland.0);
            window.on_input(Box::new(move |input| {
                if matches!(input, PlatformInput::FileDrop(FileDropEvent::Submit { .. })) {
                    let state = state.upgrade().expect("wayland client");
                    activate_app(&state);
                }
                Default::default()
            }));
        };
        attach_submit_activator(&first);
        attach_submit_activator(&second);

        // Dropping onto the unfocused second window activates it even though the first has focus.
        let common = client.state().common.clone();
        common
            .borrow()
            .system_notifications
            .set_activation_token("drp");
        dispatch_drop_input(
            &client.wayland.0,
            &second.0,
            PlatformInput::FileDrop(FileDropEvent::Submit {
                position: point(px(10.0), px(20.0)),
            }),
        );
        let token = [4, u32::from_ne_bytes(*b"drp\0")];
        assert_eq!(activated(), [[token[0], token[1], second_surface]]);
        assert_eq!(asked(), 0);
        assert!(client.state().drop_target.is_none());

        // Dropping onto a popup of the unfocused second window activates its parent toplevel.
        let popup = client.open_popup(&second, false).expect("popup");
        attach_submit_activator(&popup);
        common
            .borrow()
            .system_notifications
            .set_activation_token("pop");
        dispatch_drop_input(
            &client.wayland.0,
            &popup.0,
            PlatformInput::FileDrop(FileDropEvent::Submit {
                position: point(px(5.0), px(5.0)),
            }),
        );
        let pop_token = [4, u32::from_ne_bytes(*b"pop\0")];
        assert_eq!(
            activated(),
            [
                [token[0], token[1], second_surface],
                [pop_token[0], pop_token[1], second_surface],
            ]
        );
        assert_eq!(asked(), 0);
        assert!(client.state().drop_target.is_none());

        // Dropping onto the already focused first window does not re-activate it.
        dispatch_drop_input(
            &client.wayland.0,
            &first.0,
            PlatformInput::FileDrop(FileDropEvent::Submit {
                position: point(px(10.0), px(20.0)),
            }),
        );
        assert_eq!(activated().len(), 2);
        assert_eq!(asked(), 0);
    }

    #[test]
    fn app_activate_leaves_hidden_windows_hidden() {
        let client = TestClient::connect();
        let shown = client.open_window();
        let hidden = client.open_window();
        hidden.0.hide_for_test();

        assert_eq!(client.wayland.window_stack(), Some(vec![shown.0.handle()]));
        let topmost = client.state().topmost_toplevel();
        assert!(topmost.is_some_and(|window| window.ptr_eq(&shown.0)));

        drop(shown);
        client.wayland.activate();
        assert!(hidden.0.is_hidden());

        hidden.0.activate();
        assert_eq!(client.wayland.window_stack(), Some(vec![hidden.0.handle()]));
    }

    #[test]
    fn portal_parent_falls_back_to_topmost_toplevel_only_when_unfocused() {
        let globals = &[RegistryEvent::Global(101, "zwlr_layer_shell_v1", 4)];
        let client = TestClient::connect_with(globals, &[]);
        let keyboard = client.enable_keyboard();
        let first = client.open_window();
        let second = client.open_window();
        let layer = client.open_window_of_kind(WindowKind::LayerShell(Default::default()), None);

        // No window has keyboard focus yet: fall back to the most recent toplevel, not layer-shell.
        assert_eq!(
            client
                .state()
                .portal_parent_window()
                .map(|window| window.handle()),
            Some(second.0.handle())
        );

        // Focusing a layer-shell surface must still return None rather than a background toplevel.
        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: layer.0.surface(),
                keys: Vec::new(),
            },
        );
        assert!(client.state().portal_parent_window().is_none());

        // Focus first, then leave: unfocused fallback picks the most recently focused toplevel.
        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 2,
                surface: first.0.surface(),
                keys: Vec::new(),
            },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::Leave {
                serial: 3,
                surface: first.0.surface(),
            },
        );
        assert_eq!(
            client
                .state()
                .portal_parent_window()
                .map(|window| window.handle()),
            Some(first.0.handle())
        );

        drop(first);
        assert_eq!(
            client
                .state()
                .portal_parent_window()
                .map(|window| window.handle()),
            Some(second.0.handle())
        );
    }

    #[test]
    fn a_replaced_seat_takes_over_the_clipboard_and_window_moves() {
        let mut client = TestClient::connect_with(
            &[
                RegistryEvent::Global(100, "wl_seat", 7),
                RegistryEvent::Global(101, "wl_data_device_manager", 3),
                RegistryEvent::Global(102, "zwp_primary_selection_device_manager_v1", 1),
            ],
            &[],
        );
        let window = client.open_window();

        remove_first_seat(&mut client);
        window.start_window_move();

        let state = client.state();
        let globals = &state.globals;
        let clipboard = globals.data_device_manager.as_ref().expect("a clipboard");
        let primary_selection = globals
            .primary_selection_manager
            .as_ref()
            .expect("a primary selection");
        let toplevel = window.0.toplevel().expect("a toplevel");
        for (name, object, opcode) in [
            (
                "clipboard",
                clipboard.id(),
                wl_data_device_manager::REQ_GET_DATA_DEVICE_OPCODE,
            ),
            (
                "primary selection",
                primary_selection.id(),
                zwp_primary_selection_device_manager_v1::REQ_GET_DEVICE_OPCODE,
            ),
            ("window move", toplevel.id(), xdg_toplevel::REQ_MOVE_OPCODE),
        ] {
            let request = client.last_request(object.protocol_id(), opcode);
            let seat = state.wl_seat.id().protocol_id();
            assert!(
                request
                    .as_ref()
                    .is_some_and(|arguments| arguments.contains(&seat)),
                "{name}: {request:?} without the seat {seat}"
            );
        }
    }

    fn remove_first_seat(client: &mut TestClient) {
        // The first object that a client creates.
        const REGISTRY: u32 = 2;
        client.emit(
            REGISTRY,
            wl_registry::EVT_GLOBAL_REMOVE_OPCODE,
            &[FIRST_SEAT],
        );
    }

    #[test]
    fn rotated_outputs_report_the_mode_on_its_side() {
        use wl_output::Transform;

        let mut output = InProgressOutput::default();
        let mut size_with_transform = |transform| {
            output.handle_event(wl_output::Event::Geometry {
                x: 0,
                y: 0,
                physical_width: 600,
                physical_height: 340,
                subpixel: WEnum::Value(wl_output::Subpixel::Unknown),
                make: String::new(),
                model: String::new(),
                transform: WEnum::Value(transform),
            });
            output.handle_event(wl_output::Event::Mode {
                flags: WEnum::Value(wl_output::Mode::Current),
                width: 2560,
                height: 1440,
                refresh: 60_000,
            });
            output
                .handle_event(wl_output::Event::Done)
                .expect("a complete output")
                .size
        };
        let upright = size(DevicePixels(2560), DevicePixels(1440));
        let on_its_side = size(DevicePixels(1440), DevicePixels(2560));

        for (transform, expected) in [
            (Transform::Normal, upright),
            (Transform::_90, on_its_side),
            (Transform::_180, upright),
            (Transform::_270, on_its_side),
            (Transform::Flipped, upright),
            (Transform::Flipped90, on_its_side),
            (Transform::Flipped180, upright),
            (Transform::Flipped270, on_its_side),
        ] {
            assert_eq!(size_with_transform(transform), expected, "{transform:?}");
        }
    }

    #[test]
    fn appearance_observers_can_use_the_client() {
        let client = TestClient::connect();
        let window = client.open_window();
        let observed = Rc::new(Cell::new(None));
        window.on_appearance_changed(Box::new({
            let connection = client.wayland.0.clone();
            let observed = observed.clone();
            // `App::active_window` and the clipboard borrow the client like this.
            move || observed.set(Some(connection.try_borrow_mut().is_ok()))
        }));

        WaylandClientStatePtr(Rc::downgrade(&client.wayland.0))
            .set_appearance(WindowAppearance::Dark);
        assert_eq!(observed.get(), Some(true));
        assert_eq!(window.appearance(), WindowAppearance::Dark);
    }

    #[test]
    fn an_apps_appearance_outranks_the_desktops() {
        let client = TestClient::connect();
        let window = client.open_window();
        let choose = |appearance| {
            let state = client.wayland.0.borrow();
            state.common.borrow_mut().appearance_override = appearance;
        };
        let desktop = WaylandClientStatePtr(Rc::downgrade(&client.wayland.0));

        choose(Some(WindowAppearance::Dark));
        client.wayland.apply_appearance();
        assert_eq!(window.appearance(), WindowAppearance::Dark);
        desktop.set_appearance(WindowAppearance::Light);
        assert_eq!(window.appearance(), WindowAppearance::Dark);

        choose(None);
        client.wayland.apply_appearance();
        assert_eq!(window.appearance(), WindowAppearance::Light);
    }

    #[test]
    fn an_input_method_learns_what_the_focused_field_takes() {
        use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_v3 as ime_protocol;

        const TEXT_INPUT: RegistryEvent =
            RegistryEvent::Global(100, "zwp_text_input_manager_v3", 1);
        let client = TestClient::connect_with(&[TEXT_INPUT], &[]);
        let seat = client.state().wl_seat.clone();
        let capabilities = wayland_client::WEnum::Value(wl_seat::Capability::Keyboard);
        client.send(&seat, wl_seat::Event::Capabilities { capabilities });
        let mut window = client.open_window();
        client.state_mut().keyboard_focused_window = Some(window.0.clone());
        let ime = WaylandClientStatePtr(Rc::downgrade(&client.wayland.0));
        ime.enable_ime();
        let text_input = client.state().text_input.clone().expect("text input");
        let told = || {
            let opcode = ime_protocol::REQ_SET_CONTENT_TYPE_OPCODE;
            client.last_request(text_input.id().protocol_id(), opcode)
        };
        assert_eq!(told(), Some(vec![0, 0]));

        window.set_text_input_configuration(gpui::TextInputConfiguration {
            autocapitalize: gpui::Autocapitalize::Sentences,
            suggestions: true,
            ..Default::default()
        });
        // Completion, spell checking and capitals at the start of a sentence, in a normal field.
        assert_eq!(told(), Some(vec![0x1 | 0x2 | 0x4, 0]));
        // A new session of the input method learns it again.
        ime.restart_ime();
        assert_eq!(told(), Some(vec![0x1 | 0x2 | 0x4, 0]));
        window.set_text_input_configuration(Default::default());
        assert_eq!(told(), Some(vec![0, 0]));
    }

    #[gpui::test]
    fn focus_lost_disables_text_input_promptly_and_during_queries(cx: &mut TestAppContext) {
        use crate::linux::wayland::window::test_window::{Field, FieldHook};
        use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_v3 as ime_protocol;

        #[derive(Clone, Copy, Debug)]
        enum When {
            AfterEnable,
            DuringEnable,
            DuringUpdate,
        }

        const TEXT_INPUT: RegistryEvent =
            RegistryEvent::Global(100, "zwp_text_input_manager_v3", 1);
        let test_window = cx.add_window(|_, _| Empty);
        for when in [When::AfterEnable, When::DuringEnable, When::DuringUpdate] {
            let client = TestClient::connect_with(&[TEXT_INPUT], &[]);
            let _keyboard = client.enable_keyboard();
            let window = Rc::new(RefCell::new(client.open_window()));
            window.borrow().0.set_focused(true);
            client.state_mut().keyboard_focused_window = Some(window.borrow().0.clone());

            let hook_kind = match when {
                When::AfterEnable => None,
                When::DuringEnable => Some(FieldHook::Bounds),
                When::DuringUpdate => Some(FieldHook::Accepts),
            };
            let hook = hook_kind.map(|kind| {
                let window = window.clone();
                let callback: Box<dyn FnOnce()> = Box::new(move || {
                    let window = window.borrow();
                    window.callbacks().input_handler.clear();
                    window.text_input_state_changed(gpui::TextInputStateChange::FocusLost);
                });
                (kind, callback)
            });
            let handler = test_window
                .update(cx, |_, win, cx| {
                    PlatformInputHandler::new(
                        win.to_async(cx),
                        Box::new(Field::new("search", Default::default(), hook)),
                    )
                })
                .unwrap();
            window.borrow_mut().set_input_handler(handler);

            let ime = WaylandClientStatePtr(Rc::downgrade(&client.wayland.0));
            ime.enable_ime();
            let text_input = client.state().text_input.clone().expect("text input");
            let disables = || {
                client
                    .requests(
                        text_input.id().protocol_id(),
                        ime_protocol::REQ_DISABLE_OPCODE,
                    )
                    .len()
            };
            match when {
                When::AfterEnable => {
                    assert_eq!(ime.ime_enabled(), Some(true));
                    assert_eq!(disables(), 0);
                    let mut window = window.borrow_mut();
                    window.take_input_handler();
                    window.text_input_state_changed(gpui::TextInputStateChange::FocusLost);
                }
                When::DuringEnable => {}
                When::DuringUpdate => {
                    assert_eq!(ime.ime_enabled(), Some(true));
                    assert_eq!(disables(), 0);
                    let state = window.borrow().0.clone();
                    state.update_ime_enabled();
                }
            }
            assert_eq!(ime.ime_enabled(), Some(false), "when: {when:?}");
            assert_eq!(disables(), 1, "when: {when:?}");
        }
    }

    #[test]
    fn the_cursor_follows_the_scale_of_its_output() {
        let client = TestClient::connect_with(&[RegistryEvent::Global(100, "wl_output", 4)], &[]);
        let output = {
            let mut state = client.wayland.0.borrow_mut();
            for output in state.in_progress_outputs.values_mut() {
                output.position = Some(Point::default());
                output.size = Some(size(DevicePixels(1920), DevicePixels(1080)));
            }
            state.cursor_shape_device = None;
            state.wl_outputs[&state.output_globals[&100]].clone()
        };
        client.send(&output, wl_output::Event::Done);
        let window = client.open_window();
        let surface = window.0.surface();
        client.send(
            &surface,
            wl_surface::Event::Enter {
                output: output.clone(),
            },
        );
        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Pointer),
            },
        );
        let pointer = client.state().wl_pointer.clone().expect("a pointer");
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface,
                surface_x: 10.0,
                surface_y: 10.0,
            },
        );
        client.wayland.set_cursor_style(CursorStyle::IBeam);
        let cursor = || client.state().raster_cursor;
        assert_eq!(cursor(), Some((CursorStyle::IBeam, 1)));

        for factor in [2, 1] {
            client.send(&output, wl_output::Event::Scale { factor });
            client.send(&output, wl_output::Event::Done);
            assert_eq!(cursor(), Some((CursorStyle::IBeam, factor)));
        }

        // The desktop's cursor settings changed.
        let change_settings = || {
            let mut state = client.wayland.0.borrow_mut();
            state.raster_cursor = None;
            state.refresh_cursor_after_settings_change();
            state.raster_cursor
        };
        assert_eq!(change_settings(), Some((CursorStyle::IBeam, 1)));

        client.wayland.hide_cursor_until_mouse_moves();
        assert_eq!(change_settings(), None);
        client.wayland.0.borrow_mut().raster_cursor = Some((CursorStyle::IBeam, 1));
        client.send(&output, wl_output::Event::Scale { factor: 2 });
        client.send(&output, wl_output::Event::Done);
        assert_eq!(cursor(), Some((CursorStyle::IBeam, 1)));
    }

    #[test]
    fn a_window_is_only_drawn_again_for_an_output_that_looks_different() {
        let client = TestClient::connect();
        let output = client.state().wl_outputs.values().next().cloned();
        let output = output.expect("an output");
        let describe = |subpixel| {
            for event in [
                wl_output::Event::Geometry {
                    x: 0,
                    y: 0,
                    physical_width: 600,
                    physical_height: 340,
                    subpixel: WEnum::Value(subpixel),
                    make: String::new(),
                    model: String::new(),
                    transform: WEnum::Value(wl_output::Transform::Normal),
                },
                wl_output::Event::Mode {
                    flags: WEnum::Value(wl_output::Mode::Current),
                    width: 1920,
                    height: 1080,
                    refresh: 60_000,
                },
                wl_output::Event::Done,
            ] {
                client.send(&output, event);
            }
        };
        describe(wl_output::Subpixel::HorizontalRgb);
        let window = client.open_window();
        let surface = window.0.surface();
        let redraws = Rc::new(Cell::new(false));
        window.on_request_frame(Box::new({
            let redraws = redraws.clone();
            move |options| redraws.set(options.force_render)
        }));
        let must_redraw = || {
            window.0.frame(None, FrameRequestSource::NativeCallback);
            redraws.get()
        };

        // It appears, is minimized and comes back.
        let (entered, left) = (output.clone(), output.clone());
        client.send(&surface, wl_surface::Event::Enter { output: entered });
        assert!(!must_redraw());
        client.send(&surface, wl_surface::Event::Leave { output: left });
        assert!(!must_redraw());
        let entered = output.clone();
        client.send(&surface, wl_surface::Event::Enter { output: entered });
        assert!(!must_redraw());
        // The order of the subpixels changes how text is drawn.
        describe(wl_output::Subpixel::HorizontalBgr);
        assert!(must_redraw());
    }

    #[test]
    fn text_is_not_drawn_for_subpixels_that_an_output_does_not_have() {
        let client = TestClient::connect();
        let output = client.state().wl_outputs.values().next().cloned();
        let output = output.expect("an output");
        let window = client.open_window();
        let surface = window.0.surface();
        let redraws = Rc::new(Cell::new(false));
        window.on_request_frame(Box::new({
            let redraws = redraws.clone();
            move |options| redraws.set(options.force_render)
        }));
        let entered = output.clone();
        client.send(&surface, wl_surface::Event::Enter { output: entered });
        let describe = |subpixel| {
            for event in [
                wl_output::Event::Geometry {
                    x: 0,
                    y: 0,
                    physical_width: 600,
                    physical_height: 340,
                    subpixel: WEnum::Value(subpixel),
                    make: String::new(),
                    model: String::new(),
                    transform: WEnum::Value(wl_output::Transform::Normal),
                },
                wl_output::Event::Mode {
                    flags: WEnum::Value(wl_output::Mode::Current),
                    width: 1920,
                    height: 1080,
                    refresh: 60_000,
                },
                wl_output::Event::Done,
            ] {
                client.send(&output, event);
            }
            window.0.frame(None, FrameRequestSource::NativeCallback);
            (window.0.has_horizontal_subpixels(), redraws.replace(false))
        };
        use wl_output::Subpixel;
        assert_eq!(describe(Subpixel::HorizontalRgb), (true, false));
        assert_eq!(describe(Subpixel::None), (false, true));
        assert_eq!(describe(Subpixel::VerticalRgb), (false, true));
        assert_eq!(describe(Subpixel::Unknown), (true, true));
        assert_eq!(describe(Subpixel::HorizontalBgr), (true, true));
        assert_eq!(describe(Subpixel::VerticalBgr), (false, true));
    }

    // Mutter tells a minimized window that it left its output.
    #[test]
    fn a_window_on_no_output_keeps_its_scale() {
        // The scale of a window comes from its outputs before version 6 of `wl_compositor`.
        let client = TestClient::connect_with(
            &[
                RegistryEvent::GlobalRemove(1),
                RegistryEvent::Global(100, "wl_compositor", 5),
            ],
            &[],
        );
        let output = {
            let mut state = client.wayland.0.borrow_mut();
            for output in state.in_progress_outputs.values_mut() {
                output.position = Some(Point::default());
                output.size = Some(size(DevicePixels(3840), DevicePixels(2160)));
            }
            state.wl_outputs.values().next().cloned()
        };
        let output = output.expect("an output");
        client.send(&output, wl_output::Event::Scale { factor: 2 });
        client.send(&output, wl_output::Event::Done);
        let window = client.open_window();
        let surface = window.0.surface();
        let scales = Rc::new(RefCell::new(Vec::new()));
        window.on_resize(Box::new({
            let scales = scales.clone();
            move |_, scale| scales.borrow_mut().push(scale)
        }));

        for _ in 0..2 {
            let (entered, left) = (output.clone(), output.clone());
            client.send(&surface, wl_surface::Event::Enter { output: entered });
            assert_eq!(window.scale_factor(), 2.);
            client.send(&surface, wl_surface::Event::Leave { output: left });
            assert_eq!(window.scale_factor(), 2.);
        }
        assert_eq!(*scales.borrow(), [2.]);
    }

    #[test]
    fn windows_forget_a_disconnected_output_even_after_leaving_it() {
        const EXTERNAL: u32 = 100;
        let client =
            TestClient::connect_with(&[RegistryEvent::Global(EXTERNAL, "wl_output", 4)], &[]);
        let outputs = {
            let mut state = client.wayland.0.borrow_mut();
            for output in state.in_progress_outputs.values_mut() {
                output.position = Some(Point::default());
                output.size = Some(size(DevicePixels(1920), DevicePixels(1080)));
            }
            state.wl_outputs.values().cloned().collect::<Vec<_>>()
        };
        for output in &outputs {
            client.send(output, wl_output::Event::Done);
        }
        let external = {
            let state = client.state();
            state.wl_outputs[&state.output_globals[&EXTERNAL]].clone()
        };
        let windows = [client.open_window(), client.open_window()];
        for window in &windows {
            client.send(
                &window.0.surface(),
                wl_surface::Event::Enter {
                    output: external.clone(),
                },
            );
        }
        client.send(
            &windows[0].0.surface(),
            wl_surface::Event::Leave { output: external },
        );
        // A surface with no outputs remembers its last display while it is still connected.
        let previous = windows[0].display().unwrap().id();
        assert_eq!(windows[1].display().unwrap().id(), previous);
        let changes = Rc::new(Cell::new(0));
        for window in &windows {
            let changes = changes.clone();
            window.on_display_changed(Box::new(move || changes.set(changes.get() + 1)));
        }

        let connection = client.connection();
        let (globals, queue) = registry_queue_init::<WaylandClientStatePtr>(&connection).unwrap();
        WaylandClientStatePtr::event(
            &mut WaylandClientStatePtr(Rc::downgrade(&client.wayland.0)),
            globals.registry(),
            wl_registry::Event::GlobalRemove { name: EXTERNAL },
            globals.contents(),
            &connection,
            &queue.handle(),
        );
        let remaining = client.wayland.displays();
        assert_eq!(remaining.len(), 1);
        assert_ne!(previous, remaining[0].id());
        for window in &windows {
            assert_eq!(window.display().unwrap().id(), remaining[0].id());
        }
        assert_eq!(changes.get(), windows.len());
    }

    #[test]
    fn windows_remember_entering_an_output_before_done() {
        const EXTERNAL: u32 = 100;
        const DISCONNECTED: u32 = 101;
        let client = TestClient::connect_with(
            &[
                RegistryEvent::Global(EXTERNAL, "wl_output", 4),
                RegistryEvent::Global(DISCONNECTED, "wl_output", 4),
            ],
            &[],
        );
        let (internal, external, disconnected) = {
            let mut state = client.wayland.0.borrow_mut();
            for output in state.in_progress_outputs.values_mut() {
                output.position = Some(Point::default());
                output.size = Some(size(DevicePixels(1920), DevicePixels(1080)));
            }
            let external_id = &state.output_globals[&EXTERNAL];
            let disconnected_id = &state.output_globals[&DISCONNECTED];
            let internal = state
                .wl_outputs
                .iter()
                .find(|(id, _)| *id != external_id && *id != disconnected_id)
                .expect("внутренний дисплей")
                .1;
            (
                internal.clone(),
                state.wl_outputs[external_id].clone(),
                state.wl_outputs[disconnected_id].clone(),
            )
        };
        client.send(&internal, wl_output::Event::Scale { factor: 2 });
        client.send(&internal, wl_output::Event::Done);
        let internal_id = client.wayland.displays()[0].id();
        let windows = [client.open_window(), client.open_window()];
        let changes = [Rc::new(Cell::new(0)), Rc::new(Cell::new(0))];
        for (window, changes) in windows.iter().zip(&changes) {
            let surface = window.0.surface();
            client.send(
                &surface,
                wl_surface::Event::Enter {
                    output: internal.clone(),
                },
            );
            let changes = changes.clone();
            window.on_display_changed(Box::new(move || changes.set(changes.get() + 1)));
            client.send(
                &surface,
                wl_surface::Event::Enter {
                    output: external.clone(),
                },
            );
        }
        client.send(
            &windows[0].0.surface(),
            wl_surface::Event::Leave {
                output: internal.clone(),
            },
        );
        client.send(
            &windows[1].0.surface(),
            wl_surface::Event::Leave {
                output: external.clone(),
            },
        );
        let display_ids = || {
            windows
                .each_ref()
                .map(|window| window.display().map(|display| display.id()))
        };
        let change_counts = || changes.each_ref().map(|changes| changes.get());
        assert_eq!(display_ids(), [Some(internal_id), Some(internal_id)]);
        assert_eq!(change_counts(), [0, 0]);

        let cancelled = client.open_window();
        let surface = cancelled.0.surface();
        client.send(
            &windows[0].0.surface(),
            wl_surface::Event::Enter {
                output: disconnected.clone(),
            },
        );
        for output in [&internal, &disconnected] {
            client.send(
                &surface,
                wl_surface::Event::Enter {
                    output: output.clone(),
                },
            );
        }
        client.send(&surface, wl_surface::Event::Leave { output: internal });
        assert_eq!(cancelled.0.primary_output_scale(), 2);

        let topology_changes = Rc::new(Cell::new(0));
        let callbacks = client.state().common.borrow().callbacks.clone();
        callbacks.displays_changed.set(Box::new({
            let topology_changes = topology_changes.clone();
            move || topology_changes.set(topology_changes.get() + 1)
        }));
        let connection = client.connection();
        let (globals, queue) = registry_queue_init::<WaylandClientStatePtr>(&connection).unwrap();
        WaylandClientStatePtr::event(
            &mut WaylandClientStatePtr(Rc::downgrade(&client.wayland.0)),
            globals.registry(),
            wl_registry::Event::GlobalRemove { name: DISCONNECTED },
            globals.contents(),
            &connection,
            &queue.handle(),
        );
        assert_eq!(cancelled.0.primary_output_scale(), 1);
        assert_eq!(topology_changes.get(), 0);

        client.send(&external, wl_output::Event::Done);

        let external_id = client
            .wayland
            .displays()
            .into_iter()
            .find(|display| display.id() != internal_id)
            .expect("внешний дисплей")
            .id();
        assert_eq!(display_ids(), [Some(external_id), Some(internal_id)]);
        assert_eq!(change_counts(), [1, 0]);
        assert_eq!(topology_changes.get(), 1);
        client.send(&external, wl_output::Event::Done);
        assert_eq!(change_counts(), [1, 0]);
    }

    #[test]
    fn scaled_outputs_keep_their_logical_position() {
        let client = TestClient::connect();
        let output = client.state().wl_outputs.values().next().cloned();
        let output = output.expect("an output");
        for event in [
            // To the right of a 1920 pixels wide output.
            wl_output::Event::Geometry {
                x: 1920,
                y: 0,
                physical_width: 600,
                physical_height: 340,
                subpixel: WEnum::Value(wl_output::Subpixel::Unknown),
                make: String::new(),
                model: String::new(),
                transform: WEnum::Value(wl_output::Transform::Normal),
            },
            wl_output::Event::Mode {
                flags: WEnum::Value(wl_output::Mode::Current),
                width: 3840,
                height: 2160,
                refresh: 60_000,
            },
            wl_output::Event::Scale { factor: 2 },
            wl_output::Event::Done,
        ] {
            client.send(&output, event);
        }

        let displays = client.wayland.displays();
        assert_eq!(
            displays[0].bounds(),
            Bounds::new(point(px(1920.), px(0.)), size(px(1920.), px(1080.)))
        );
    }

    #[test]
    fn a_fractionally_scaled_output_has_its_logical_size() {
        const XDG_OUTPUT_MANAGER: RegistryEvent =
            RegistryEvent::Global(6, "zxdg_output_manager_v1", 3);

        // A 3840x2160 monitor, for which `wl_output` reports the scale 2.
        for (logical, expected) in [
            // At 150%.
            ((2560, 1440), size(px(2560.), px(1440.))),
            // At 200% in Mutter's physical layout mode.
            ((3840, 2160), size(px(1920.), px(1080.))),
        ] {
            let client = TestClient::connect_with(&[XDG_OUTPUT_MANAGER], &[]);
            let (id, output, xdg_output) = {
                let state = client.state();
                let (id, output) = state.wl_outputs.iter().next().expect("an output");
                let xdg_output = state.in_progress_outputs[id].xdg_output.clone();
                (
                    id.clone(),
                    output.clone(),
                    xdg_output.expect("an xdg_output"),
                )
            };
            for event in [
                wl_output::Event::Geometry {
                    x: 0,
                    y: 0,
                    physical_width: 600,
                    physical_height: 340,
                    subpixel: WEnum::Value(wl_output::Subpixel::Unknown),
                    make: String::new(),
                    model: String::new(),
                    transform: WEnum::Value(wl_output::Transform::Normal),
                },
                wl_output::Event::Mode {
                    flags: WEnum::Value(wl_output::Mode::Current),
                    width: 3840,
                    height: 2160,
                    refresh: 60_000,
                },
                wl_output::Event::Scale { factor: 2 },
            ] {
                client.send(&output, event);
            }
            let (width, height) = logical;
            client.send_with_data(
                &xdg_output,
                zxdg_output_v1::Event::LogicalSize { width, height },
                &id,
            );
            client.send(&output, wl_output::Event::Done);

            let displays = client.wayland.displays();
            assert_eq!(displays[0].bounds().size, expected, "{logical:?}");
        }
    }

    /// Describes the only output with a `wl_output` at (0, 0) and these events of its
    /// `zxdg_output_v1`. Returns the display that the app gets.
    fn display_with(events: Vec<zxdg_output_v1::Event>) -> Rc<dyn PlatformDisplay> {
        const XDG_OUTPUT_MANAGER: RegistryEvent =
            RegistryEvent::Global(6, "zxdg_output_manager_v1", 3);

        let client = TestClient::connect_with(&[XDG_OUTPUT_MANAGER], &[]);
        let (id, output, xdg_output) = {
            let mut state = client.wayland.0.borrow_mut();
            let (id, output) = state.wl_outputs.iter().next().expect("an output");
            let (id, output) = (id.clone(), output.clone());
            let in_progress = state.in_progress_outputs.get_mut(&id).expect("an output");
            in_progress.position = Some(Point::default());
            in_progress.size = Some(size(DevicePixels(1920), DevicePixels(1080)));
            let xdg_output = in_progress.xdg_output.clone().expect("an xdg_output");
            (id, output, xdg_output)
        };
        for event in events {
            client.send_with_data(&xdg_output, event, &id);
        }
        client.send(&output, wl_output::Event::Done);
        client.wayland.displays().remove(0)
    }

    #[test]
    fn outputs_are_where_xdg_output_places_them() {
        // Compositors based on wlroots, like Sway, place every `wl_output` at (0, 0).
        let display = display_with(vec![
            zxdg_output_v1::Event::LogicalPosition { x: 2560, y: -360 },
            zxdg_output_v1::Event::LogicalSize {
                width: 1920,
                height: 1080,
            },
        ]);
        assert_eq!(
            display.bounds(),
            Bounds::new(point(px(2560.), px(-360.)), size(px(1920.), px(1080.)))
        );
        // Without `zxdg_output_v1`, the position of the `wl_output` counts.
        assert_eq!(display_with(vec![]).bounds().origin, Point::default());
    }

    #[test]
    fn outputs_can_be_named_by_xdg_output() {
        // A `wl_output` has a name since version 4, and a `zxdg_output_v1` had it before.
        let name = "DP-1".to_owned();
        let display = display_with(vec![zxdg_output_v1::Event::Name { name }]);
        let uuid = Uuid::new_v5(&Uuid::NAMESPACE_DNS, b"DP-1");
        assert_eq!(display.uuid().ok(), Some(uuid));
    }

    #[test]
    fn a_new_client_inset_moves_the_window_geometry() {
        use wayland_protocols::xdg::shell::client::xdg_surface;
        use zxdg_toplevel_decoration_v1::Mode;

        fn configure(client: &mut TestClient, window: &WaylandWindow, width: u32, height: u32) {
            let toplevel = window.0.toplevel().expect("a toplevel").id();
            let xdg_surface = window.0.xdg_surface().expect("an xdg_surface").id();
            client.emit(
                toplevel.protocol_id(),
                xdg_toplevel::EVT_CONFIGURE_OPCODE,
                &[width, height, 0],
            );
            client.emit(
                xdg_surface.protocol_id(),
                xdg_surface::EVT_CONFIGURE_OPCODE,
                &[1],
            );
        }

        let mut client = TestClient::connect_with(
            &[RegistryEvent::Global(100, "zxdg_decoration_manager_v1", 1)],
            &[],
        );
        let window = client.open_window();
        let decoration_manager = client.state().globals.decoration_manager.clone();
        let decoration = client
            .last_request(
                decoration_manager.expect("a manager").id().protocol_id(),
                zxdg_decoration_manager_v1::REQ_GET_TOPLEVEL_DECORATION_OPCODE,
            )
            .expect("a decoration")[0];

        // GPUI asks for server decorations, but the compositor leaves them to the window.
        window.request_decorations(gpui::WindowDecorations::Server);
        window.set_client_inset(px(0.));
        client.emit(
            decoration,
            zxdg_toplevel_decoration_v1::EVT_CONFIGURE_OPCODE,
            &[Mode::ClientSide.into()],
        );
        configure(&mut client, &window, 0, 0);
        // The next frame draws a shadow.
        window.set_client_inset(px(10.));

        let xdg_surface = window.0.xdg_surface().expect("an xdg_surface").id();
        let geometry = client.last_request(
            xdg_surface.protocol_id(),
            xdg_surface::REQ_SET_WINDOW_GEOMETRY_OPCODE,
        );
        assert_eq!(geometry, Some(vec![10, 10, 780, 580]));

        // When the window is focused, the compositor repeats the size it knows.
        configure(&mut client, &window, 780, 580);
        assert_eq!(window.content_size(), size(px(800.), px(600.)));
    }

    #[test]
    fn client_inset_after_resize_uses_the_requested_size() {
        use wayland_protocols::xdg::shell::client::xdg_surface;
        use zxdg_toplevel_decoration_v1::Mode;

        for (mode, expected) in [
            (Mode::ServerSide, vec![0, 0, 1000, 700]),
            (Mode::ClientSide, vec![10, 10, 980, 680]),
        ] {
            let mut client = TestClient::connect_with(
                &[RegistryEvent::Global(100, "zxdg_decoration_manager_v1", 1)],
                &[],
            );
            let mut window = client.open_window();
            let decoration_manager = client.state().globals.decoration_manager.clone();
            let decoration = client
                .last_request(
                    decoration_manager.expect("a manager").id().protocol_id(),
                    zxdg_decoration_manager_v1::REQ_GET_TOPLEVEL_DECORATION_OPCODE,
                )
                .expect("a decoration")[0];
            client.emit(
                decoration,
                zxdg_toplevel_decoration_v1::EVT_CONFIGURE_OPCODE,
                &[mode.into()],
            );

            let surface = window.0.xdg_surface().expect("an xdg_surface").id();
            client.emit(
                surface.protocol_id(),
                xdg_surface::EVT_CONFIGURE_OPCODE,
                &[1],
            );
            assert!(window.0.is_configured());

            window.resize(size(px(1000.), px(700.)));
            assert_eq!(window.content_size(), size(px(800.), px(600.)));
            window.set_client_inset(px(10.));

            let geometry = client.last_request(
                surface.protocol_id(),
                xdg_surface::REQ_SET_WINDOW_GEOMETRY_OPCODE,
            );
            assert_eq!(geometry, Some(expected), "{mode:?}");
        }
    }

    fn configure_resize_test_window(
        client: &TestClient,
        window: &WaylandWindow,
        serial: u32,
        (width, height): (i32, i32),
        state: xdg_toplevel::State,
    ) {
        use wayland_protocols::xdg::shell::client::xdg_surface;

        let surface_id = window.0.surface().id();
        let toplevel = window.0.toplevel().expect("объект xdg_toplevel");
        let surface = window.0.xdg_surface().expect("объект xdg_surface");
        client.send_with_data(
            &toplevel,
            xdg_toplevel::Event::Configure {
                width,
                height,
                states: (state as u32).to_ne_bytes().to_vec(),
            },
            &surface_id,
        );
        client.send_with_data(
            &surface,
            xdg_surface::Event::Configure { serial },
            &surface_id,
        );
    }

    #[test]
    fn client_inset_after_resize_with_a_sizeless_configure() {
        use wayland_protocols::xdg::shell::client::xdg_surface;
        use xdg_toplevel::State;

        let mut client = TestClient::connect_with_foreground_executor(&[]);
        let mut window = client.open_window();
        configure_resize_test_window(&client, &window, 1, (0, 0), State::Activated);
        assert!(window.0.is_configured());

        let requested_size = size(px(1000.), px(700.));
        window.resize(requested_size);
        configure_resize_test_window(&client, &window, 2, (0, 0), State::Activated);
        assert_eq!(window.content_size(), size(px(800.), px(600.)));

        client.dispatch();
        assert_eq!(window.content_size(), requested_size);
        window.set_client_inset(px(10.));

        let surface = window.0.xdg_surface().expect("объект xdg_surface");
        let geometry = client.last_request(
            surface.id().protocol_id(),
            xdg_surface::REQ_SET_WINDOW_GEOMETRY_OPCODE,
        );
        assert_eq!(geometry, Some(vec![10, 10, 980, 680]));
    }

    #[test]
    fn queued_resize_respects_compositor_constraints() {
        use wayland_protocols::xdg::shell::client::xdg_surface;
        use xdg_toplevel::State;
        use zxdg_toplevel_decoration_v1::Mode;

        for (state, configured, expected) in [
            (State::Resizing, (900, 650), (900, 650)),
            (State::Activated, (800, 600), (1000, 700)),
        ] {
            let mut client =
                TestClient::connect_with_foreground_executor(&[RegistryEvent::Global(
                    100,
                    "zxdg_decoration_manager_v1",
                    1,
                )]);
            let mut window = client.open_window();
            let decoration_manager = client.state().globals.decoration_manager.clone();
            let decoration = client
                .last_request(
                    decoration_manager
                        .expect("менеджер декораций")
                        .id()
                        .protocol_id(),
                    zxdg_decoration_manager_v1::REQ_GET_TOPLEVEL_DECORATION_OPCODE,
                )
                .expect("объект декораций")[0];
            client.emit(
                decoration,
                zxdg_toplevel_decoration_v1::EVT_CONFIGURE_OPCODE,
                &[Mode::ServerSide.into()],
            );
            configure_resize_test_window(&client, &window, 1, (0, 0), State::Activated);
            assert!(window.0.is_configured());

            let sizes = Rc::new(RefCell::new(Vec::new()));
            window.on_resize(Box::new({
                let sizes = sizes.clone();
                move |size, _| sizes.borrow_mut().push(size)
            }));

            window.resize(size(px(1000.), px(700.)));
            configure_resize_test_window(&client, &window, 2, configured, state);
            client.dispatch();

            let (width, height) = expected;
            let expected_size = size(px(width as f32), px(height as f32));
            let surface = window.0.xdg_surface().expect("объект xdg_surface");
            let geometry = client.last_request(
                surface.id().protocol_id(),
                xdg_surface::REQ_SET_WINDOW_GEOMETRY_OPCODE,
            );
            assert_eq!(
                (window.content_size(), geometry, sizes.borrow().as_slice()),
                (
                    expected_size,
                    Some(vec![0, 0, width, height]),
                    &[expected_size][..]
                ),
                "{state:?}",
            );

            configure_resize_test_window(&client, &window, 3, (1400, 1000), State::Maximized);
            configure_resize_test_window(&client, &window, 4, (0, 0), State::Activated);
            assert_eq!(window.content_size(), expected_size, "{state:?}");
        }
    }

    #[test]
    fn queued_resize_only_applies_the_latest_request() {
        use wayland_protocols::xdg::shell::client::xdg_surface;

        let mut client = TestClient::connect_with_foreground_executor(&[]);
        let mut window = client.open_window();
        let surface = window.0.xdg_surface().expect("объект xdg_surface");
        client.emit(
            surface.id().protocol_id(),
            xdg_surface::EVT_CONFIGURE_OPCODE,
            &[1],
        );

        let sizes = Rc::new(RefCell::new(Vec::new()));
        window.on_resize(Box::new({
            let sizes = sizes.clone();
            move |size, _| sizes.borrow_mut().push(size)
        }));

        window.resize(size(px(1000.), px(700.)));
        let requested_size = size(px(1100.), px(750.));
        window.resize(requested_size);
        client.dispatch();

        assert_eq!(*sizes.borrow(), [requested_size]);
        let geometry = client.last_request(
            surface.id().protocol_id(),
            xdg_surface::REQ_SET_WINDOW_GEOMETRY_OPCODE,
        );
        assert_eq!(geometry, Some(vec![0, 0, 1100, 750]));
    }

    #[test]
    fn a_late_answer_to_an_older_resize_keeps_the_newer_size() {
        use xdg_toplevel::State;

        let mut client = TestClient::connect_with_foreground_executor(&[]);
        let mut window = client.open_window();
        configure_resize_test_window(&client, &window, 1, (800, 600), State::Activated);
        let [first, second] = [size(px(1000.), px(700.)), size(px(900.), px(650.))];
        let resize_twice = |client: &mut TestClient, window: &mut WaylandWindow| {
            for requested in [first, second] {
                window.resize(requested);
                client.dispatch();
                assert_eq!(window.content_size(), requested);
            }
        };

        resize_twice(&mut client, &mut window);
        configure_resize_test_window(&client, &window, 2, (1000, 700), State::Activated);
        assert_eq!(window.content_size(), second);
        assert!(window.0.redraws());
        configure_resize_test_window(&client, &window, 3, (900, 650), State::Activated);
        assert_eq!(window.content_size(), second);
        // Nothing is left to answer, so this is a new size.
        configure_resize_test_window(&client, &window, 4, (1000, 700), State::Activated);
        assert_eq!(window.content_size(), first);

        // The compositor chooses the size of a tiled window, one that the user drags, and one
        // that it doesn't let the app resize.
        for (configured, state, expected) in [
            ((1000, 700), State::TiledLeft, first),
            ((1000, 700), State::Resizing, first),
            ((800, 600), State::Activated, size(px(800.), px(600.))),
        ] {
            configure_resize_test_window(&client, &window, 5, (850, 610), State::Activated);
            resize_twice(&mut client, &mut window);
            configure_resize_test_window(&client, &window, 6, configured, state);
            assert_eq!(window.content_size(), expected, "{state:?}");
        }
    }

    #[test]
    fn windows_opened_from_a_popup_belong_to_the_window_below_it() {
        // A window with a menu open, and a submenu open from that menu.
        let popup_parent = |window: &&str| match *window {
            "submenu" => Some("menu"),
            "menu" => Some("window"),
            _ => None,
        };
        for focused in ["window", "menu", "submenu"] {
            assert_eq!(outside_popups(focused, popup_parent), "window", "{focused}");
        }
    }

    #[test]
    fn a_resized_popup_gets_the_requested_size_with_its_shadow() {
        use wayland_protocols::xdg::shell::client::{xdg_popup, xdg_surface};

        // Grants the size of the last positioner.
        fn configure(client: &mut TestClient, popup: &WaylandWindow) {
            let wm_base = client.state().globals.wm_base.id().protocol_id();
            let xdg_surface = popup.0.xdg_surface().expect("an xdg_surface").id();
            let xdg_surface = xdg_surface.protocol_id();
            let positioner = client
                .last_request(wm_base, xdg_wm_base::REQ_CREATE_POSITIONER_OPCODE)
                .expect("a positioner")[0];
            let size = client
                .last_request(positioner, xdg_positioner::REQ_SET_SIZE_OPCODE)
                .expect("the positioner's size");
            let xdg_popup = client
                .last_request(xdg_surface, xdg_surface::REQ_GET_POPUP_OPCODE)
                .expect("an xdg_popup")[0];
            client.emit(
                xdg_popup,
                xdg_popup::EVT_CONFIGURE_OPCODE,
                &[0, 0, size[0], size[1]],
            );
            client.emit(xdg_surface, xdg_surface::EVT_CONFIGURE_OPCODE, &[1]);
        }

        let mut client = TestClient::connect();
        let parent = client.open_window();
        let options = gpui::popup::PopupOptions {
            parent: parent.0.handle(),
            anchor_rect: Bounds::new(point(px(200.), px(140.)), size(px(1.), px(1.))),
            anchor: Default::default(),
            gravity: Default::default(),
            constraint_adjustment: Default::default(),
            offset: Default::default(),
            grab: false,
        };
        let mut popup =
            client.open_window_of_kind(WindowKind::AnchoredPopup(options), Some(&parent));
        configure(&mut client, &popup);

        popup.set_client_inset(px(10.));
        popup.resize(size(px(200.), px(100.)));
        configure(&mut client, &popup);
        assert_eq!(popup.content_size(), size(px(200.), px(100.)));
    }

    #[test]
    fn a_popup_with_a_grab_closes_those_it_is_not_anchored_to() {
        let client = TestClient::connect();
        let mut popups = Vec::new();
        // Also tells which of the popups are on the screen now, the first one first.
        let mut open = |parent: &WaylandWindow, grab| {
            let popup = Rc::new(client.open_popup(parent, grab).expect("a popup"));
            let is_closed = Rc::new(Cell::new(false));
            popup.on_close(Box::new({
                let is_closed = is_closed.clone();
                move || is_closed.set(true)
            }));
            popups.push((popup.clone(), is_closed));
            let on_screen = popups
                .iter()
                .map(|(popup, is_closed)| {
                    assert_eq!(popup.0.is_dismissed(), is_closed.get());
                    !is_closed.get()
                })
                .collect::<Vec<_>>();
            (popup, on_screen)
        };

        let window = client.open_window();
        // Nothing was pressed yet, so this one gets no grab.
        let (_first, on_screen) = open(&window, true);
        assert_eq!(on_screen, [true]);
        client
            .wayland
            .0
            .borrow_mut()
            .serial_tracker
            .update(SerialKind::MousePress, 1);

        let (menu, on_screen) = open(&window, true);
        assert_eq!(on_screen, [true, true]);
        let (_submenu, on_screen) = open(&menu, true);
        assert_eq!(on_screen, [true, true, true]);
        let (_other_submenu, on_screen) = open(&menu, true);
        assert_eq!(on_screen, [true, true, false, true]);
        let (_tooltip_in_menu, on_screen) = open(&menu, false);
        assert_eq!(on_screen, [true, true, false, true, true]);
        let (_tooltip, on_screen) = open(&window, false);
        assert_eq!(on_screen, [true, true, false, true, true, true]);
        let (_other_menu, on_screen) = open(&window, true);
        assert_eq!(on_screen, [true, false, false, false, false, true, true]);

        assert!(client.open_popup(&menu, true).is_err());

        let grabs = popups.iter().map(|(popup, _)| {
            let xdg_surface = popup.0.xdg_surface().expect("an xdg_surface").id();
            let get_popup = client
                .last_request(xdg_surface.protocol_id(), xdg_surface::REQ_GET_POPUP_OPCODE)
                .expect("an xdg_popup");
            client
                .requests(get_popup[0], xdg_popup::REQ_GRAB_OPCODE)
                .len()
        });
        assert!(grabs.eq([0, 1, 1, 1, 0, 0, 1]));
    }

    #[test]
    fn a_popup_with_a_grab_is_not_grabbed_under_one_without() {
        let client = TestClient::connect();
        let window = client.open_window();
        client
            .wayland
            .0
            .borrow_mut()
            .serial_tracker
            .update(SerialKind::MousePress, 1);

        let tooltip = client.open_popup(&window, false).expect("a popup");
        let menu = client.open_popup(&tooltip, true).expect("a popup");
        let xdg_surface = menu.0.xdg_surface().expect("an xdg_surface").id();
        let get_popup = client
            .last_request(xdg_surface.protocol_id(), xdg_surface::REQ_GET_POPUP_OPCODE)
            .expect("an xdg_popup");
        // The compositor ends the connection for a grab on a popup whose parent took none.
        assert_eq!(
            client
                .requests(get_popup[0], xdg_popup::REQ_GRAB_OPCODE)
                .len(),
            0
        );
    }

    #[test]
    fn only_a_toplevel_is_exported_to_the_portal() {
        // A menu open over a window, and one open over a layer-shell panel.
        let popup_parent = |window: &&str| match *window {
            "window menu" => Some("window"),
            "panel menu" => Some("panel"),
            _ => None,
        };
        for (focused, parent) in [
            ("window", Some("window")),
            ("window menu", Some("window")),
            ("panel", None),
            ("panel menu", None),
        ] {
            assert_eq!(
                portal_parent(focused, popup_parent, |window| *window == "window"),
                parent,
                "{focused}"
            );
        }
    }

    #[test]
    fn held_key_uses_the_current_repeat_rate_until_disabled() {
        let client = TestClient::connect();
        let keyboard = client.enable_keyboard();
        let set_rate = |rate| {
            client.send(
                &keyboard,
                wl_keyboard::Event::RepeatInfo { rate, delay: 300 },
            )
        };

        let context = new_xkb_context().expect("контекст XKB");
        let keymap = xkb::Keymap::new_from_string(
            &context,
            TEST_KEYMAP.to_owned(),
            xkb::KEYMAP_FORMAT_TEXT_V1,
            KEYMAP_COMPILE_NO_FLAGS,
        )
        .expect("тестовая раскладка");
        let repeatable = Keycode::new(38);
        let non_repeatable = Keycode::new(56);
        assert!(keymap.key_repeats(repeatable));
        assert!(!keymap.key_repeats(non_repeatable));

        let keymap_state = xkb::State::new(&keymap);
        let press = |key| {
            client
                .wayland
                .0
                .borrow_mut()
                .repeat
                .start(key, &keymap_state)
        };
        let interval = |id| client.state().repeat.interval_for(id);

        set_rate(25);
        let first = press(repeatable).expect("повтор включён");
        assert_eq!(interval(first), Some(Duration::from_millis(40)));
        set_rate(20);
        assert_eq!(interval(first), Some(Duration::from_millis(50)));
        set_rate(0);
        assert_eq!(interval(first), None);
        set_rate(25);
        assert_eq!(interval(first), None);

        let second = press(repeatable).expect("повтор снова включён");
        assert_eq!(interval(first), None);
        assert_eq!(interval(second), Some(Duration::from_millis(40)));
        assert_eq!(press(non_repeatable), None);
        assert_eq!(interval(second), None);

        let third = press(repeatable).expect("новое нажатие запускает повтор");
        assert_eq!(interval(second), None);
        assert_eq!(interval(third), Some(Duration::from_millis(40)));
        set_rate(0);
        assert_eq!(press(repeatable), None);
        assert_eq!(press(non_repeatable), None);
    }

    #[test]
    fn keys_the_compositor_repeats_are_held() {
        let client = TestClient::connect();
        let window = client.open_window();
        let keys = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let keys = keys.clone();
            move |input| {
                if let PlatformInput::KeyDown(event) = input {
                    keys.borrow_mut().push((event.keystroke.key, event.is_held));
                }
                gpui::DispatchEventResult::default()
            }
        }));

        let keyboard = client.enable_keyboard();
        // `keymap_file` names files after their length, and other tests use the shorter one.
        let keymap = format!(
            "{TEST_KEYMAP}

"
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(keymap.as_bytes()),
                size: keymap.len() as u32,
            },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                keys: Vec::new(),
            },
        );
        // The compositor repeats keys itself, so the client must not.
        client.send(
            &keyboard,
            wl_keyboard::Event::RepeatInfo { rate: 0, delay: 0 },
        );
        let send_key = |key: u32, state| {
            client.send(
                &keyboard,
                wl_keyboard::Event::Key {
                    serial: 2,
                    time: 0,
                    key: key - MIN_KEYCODE,
                    state: WEnum::Value(state),
                },
            );
            keys.take()
        };

        use wl_keyboard::KeyState::{Pressed, Released, Repeated};
        assert_eq!(send_key(38, Pressed), [("a".to_owned(), false)]);
        assert_eq!(send_key(38, Repeated), [("a".to_owned(), true)]);
        assert_eq!(send_key(38, Released), []);
        // An input method took the press and passes on the repeats, for example of Backspace
        // after it deleted the text being composed.
        assert_eq!(send_key(56, Repeated), [("b".to_owned(), true)]);
    }

    #[test]
    fn a_release_has_the_key_name_of_its_press() {
        const DIGIT: u32 = 10;
        const SHIFT: u32 = 50;
        const SHIFT_MASK: u32 = 1;
        const KEYMAP: &str = r#"xkb_keymap {
            xkb_keycodes "gpui" { <AE01> = 10; <LFSH> = 50; };
            xkb_types "gpui" {
                type "ONE_LEVEL" { modifiers = None; };
                type "TWO_LEVEL" { modifiers = Shift; map[Shift] = Level2; };
            };
            xkb_compat "gpui" { };
            xkb_symbols "gpui" {
                key <AE01> { type = "TWO_LEVEL", [ 1, exclam ] };
                key <LFSH> { [ Shift_L ] };
                modifier_map Shift { <LFSH> };
            };
        };"#;

        let client = TestClient::connect();
        let window = client.open_window();
        let keys = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let keys = keys.clone();
            move |input| {
                match input {
                    PlatformInput::KeyDown(event) => keys.borrow_mut().push(event.keystroke.key),
                    PlatformInput::KeyUp(event) => keys.borrow_mut().push(event.keystroke.key),
                    _ => {}
                }
                gpui::DispatchEventResult::default()
            }
        }));

        let keyboard = client.enable_keyboard();
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(KEYMAP.as_bytes()),
                size: KEYMAP.len() as u32,
            },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                keys: Vec::new(),
            },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::RepeatInfo { rate: 0, delay: 0 },
        );
        let send_modifiers = |mods_depressed| {
            client.send(
                &keyboard,
                wl_keyboard::Event::Modifiers {
                    serial: 2,
                    mods_depressed,
                    mods_latched: 0,
                    mods_locked: 0,
                    group: 0,
                },
            );
        };
        let send_key = |keycode: u32, state| {
            client.send(
                &keyboard,
                wl_keyboard::Event::Key {
                    serial: 2,
                    time: 0,
                    key: keycode - MIN_KEYCODE,
                    state: WEnum::Value(state),
                },
            );
        };

        use wl_keyboard::KeyState::{Pressed, Released};
        send_key(SHIFT, Pressed);
        send_modifiers(SHIFT_MASK);
        send_key(DIGIT, Pressed);
        send_key(SHIFT, Released);
        send_modifiers(0);
        send_key(DIGIT, Released);
        assert_eq!(keys.take(), ["!", "!"]);
        // The next press starts over.
        send_key(DIGIT, Pressed);
        send_key(DIGIT, Released);
        assert_eq!(keys.take(), ["1", "1"]);
    }

    #[test]
    fn client_key_repeat_uses_modifiers_after_shift_release() {
        const DIGIT: u32 = 10;
        const E: u32 = 26;
        const DEAD_ACUTE: u32 = 48;
        const SHIFT: u32 = 50;
        const RIGHT: u32 = 114;
        const SHIFT_MASK: u32 = 1;
        const KEYMAP: &str = r#"xkb_keymap {
            xkb_keycodes "gpui" {
                <AE01> = 10; <AD03> = 26; <AC11> = 48; <LFSH> = 50; <RGHT> = 114;
            };
            xkb_types "gpui" {
                type "ONE_LEVEL" { modifiers = None; };
                type "TWO_LEVEL" { modifiers = Shift; map[Shift] = Level2; };
            };
            xkb_compat "gpui" { };
            xkb_symbols "gpui" {
                key <AE01> { type = "TWO_LEVEL", [ 1, exclam ], repeat = yes };
                key <AD03> { [ e ], repeat = yes };
                key <AC11> { type = "TWO_LEVEL", [ dead_acute, quotedbl ], repeat = yes };
                key <LFSH> { [ Shift_L ], repeat = no };
                key <RGHT> { type = "ONE_LEVEL", [ Right ], repeat = yes };
                modifier_map Shift { <LFSH> };
            };
        };"#;

        let client = TestClient::connect();
        let window = client.open_window();
        let keys = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let keys = keys.clone();
            move |input| {
                if let PlatformInput::KeyDown(event) = input {
                    keys.borrow_mut().push((
                        event.keystroke.key,
                        event.keystroke.key_char,
                        event.is_held,
                        event.keystroke.modifiers.shift,
                    ));
                }
                gpui::DispatchEventResult::default()
            }
        }));

        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Keyboard),
            },
        );
        let keyboard = client.state().wl_keyboard.clone().expect("клавиатура");
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(KEYMAP.as_bytes()),
                size: KEYMAP.len() as u32,
            },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::RepeatInfo { rate: 25, delay: 0 },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                keys: Vec::new(),
            },
        );
        let context = new_xkb_context().expect("контекст XKB");
        let compose = xkb::compose::Table::new_from_buffer(
            &context,
            "<dead_acute> <e> : \"é\" eacute\n",
            "C",
            xkb::compose::FORMAT_TEXT_V1,
            xkb::compose::COMPILE_NO_FLAGS,
        )
        .expect("таблица составного ввода");
        client.wayland.0.borrow_mut().compose_state = Some(xkb::compose::State::new(
            &compose,
            xkb::compose::STATE_NO_FLAGS,
        ));
        let send_modifiers = |mods_depressed| {
            client.send(
                &keyboard,
                wl_keyboard::Event::Modifiers {
                    serial: 2,
                    mods_depressed,
                    mods_latched: 0,
                    mods_locked: 0,
                    group: 0,
                },
            );
        };
        let send_key = |keycode, key_state| {
            client.send(
                &keyboard,
                wl_keyboard::Event::Key {
                    serial: 2,
                    time: 0,
                    key: keycode - MIN_KEYCODE,
                    state: WEnum::Value(key_state),
                },
            );
        };

        use wl_keyboard::KeyState::{Pressed, Released};
        let mut timer_loop = calloop::EventLoop::try_new().expect("цикл событий таймера");
        let original_loop = mem::replace(
            &mut client.wayland.0.borrow_mut().loop_handle,
            timer_loop.handle(),
        );
        let mut tick = || {
            timer_loop
                .dispatch(Duration::ZERO, &mut ())
                .expect("обработка таймера повтора");
            keys.take()
        };
        send_modifiers(0);
        let [arrow, digit] = [RIGHT, DIGIT].map(|keycode| {
            send_key(SHIFT, Pressed);
            send_modifiers(SHIFT_MASK);
            send_key(keycode, Pressed);
            send_key(SHIFT, Released);
            send_modifiers(0);
            let events = tick();
            send_key(keycode, Released);
            events
        });
        send_key(DEAD_ACUTE, Pressed);
        send_key(SHIFT, Pressed);
        send_modifiers(SHIFT_MASK);
        let preedit = tick();
        send_key(SHIFT, Released);
        send_modifiers(0);
        send_key(DEAD_ACUTE, Released);
        send_key(E, Pressed);
        send_key(SHIFT, Pressed);
        send_modifiers(SHIFT_MASK);
        let composed = tick();
        send_key(SHIFT, Released);
        send_modifiers(0);
        send_key(E, Released);
        client.wayland.0.borrow_mut().loop_handle = original_loop;

        assert_eq!(
            arrow,
            [
                ("right".to_owned(), None, false, true),
                ("right".to_owned(), None, true, false),
            ]
        );
        assert_eq!(
            digit,
            [
                ("!".to_owned(), Some("!".to_owned()), false, false),
                ("1".to_owned(), Some("1".to_owned()), true, false),
            ]
        );
        assert_eq!(preedit.len(), 2);
        assert_eq!(preedit[0].0, preedit[1].0);
        assert_eq!(preedit[1].1, None);
        assert!(preedit[1].2);
        assert_eq!(
            composed,
            [
                ("é".to_owned(), Some("é".to_owned()), false, false),
                ("é".to_owned(), Some("é".to_owned()), true, false),
            ],
        );
    }

    struct InsertedText(Rc<RefCell<String>>);

    impl InputHandler for InsertedText {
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

        fn replace_text_in_range(
            &mut self,
            _: Option<Range<usize>>,
            text: &str,
            _: &mut Window,
            _: &mut App,
        ) {
            self.0.borrow_mut().push_str(text);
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

    #[gpui::test]
    fn composed_keys_the_compositor_repeats_keep_their_text(cx: &mut TestAppContext) {
        let context = xkb::Context::new(xkb::CONTEXT_NO_ENVIRONMENT_NAMES);
        let keymap = xkb::Keymap::new_from_names(
            &context,
            "evdev",
            "pc105",
            "us",
            "altgr-intl",
            Some("compose:menu".to_owned()),
            xkb::COMPILE_NO_FLAGS,
        )
        .expect("карта клавиатуры");
        let keycode = |name| keymap.key_by_name(name).expect("код клавиши");
        let compose = keycode("MENU");
        let apostrophe = keycode("AC11");
        let e = keycode("AD03");
        let control = keycode("LCTL");
        let shift = keycode("LFSH");
        let altgr = keycode("RALT");
        let keymap_text = keymap.get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1);

        let client = TestClient::connect();
        let mut window = client.open_window();
        let inserted = Rc::new(RefCell::new(String::new()));
        let handler = cx
            .add_window(|_, _| Empty)
            .update(cx, |_, window, cx| {
                PlatformInputHandler::new(
                    window.to_async(cx),
                    Box::new(InsertedText(inserted.clone())),
                )
            })
            .expect("обработчик текстового ввода");
        window.set_input_handler(handler);
        let keys = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let keys = keys.clone();
            move |input| {
                if let PlatformInput::KeyDown(event) = input {
                    keys.borrow_mut().push((event.keystroke, event.is_held));
                }
                gpui::DispatchEventResult {
                    propagate: true,
                    default_prevented: false,
                }
            }
        }));

        let keyboard = client.enable_keyboard();
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(keymap_text.as_bytes()),
                size: keymap_text.len() as u32,
            },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::RepeatInfo { rate: 0, delay: 0 },
        );
        let enter = || {
            client.send(
                &keyboard,
                wl_keyboard::Event::Enter {
                    serial: 1,
                    surface: window.0.surface(),
                    keys: Vec::new(),
                },
            )
        };
        enter();
        let table = xkb::compose::Table::new_from_buffer(
            &context,
            "<Multi_key> <apostrophe> <e> : \"é\" eacute\n<dead_acute> <e> : \"é\" eacute\n",
            "C",
            xkb::compose::FORMAT_TEXT_V1,
            xkb::compose::COMPILE_NO_FLAGS,
        )
        .expect("test compose table");
        client.wayland.0.borrow_mut().compose_state = Some(xkb::compose::State::new(
            &table,
            xkb::compose::STATE_NO_FLAGS,
        ));
        let send_key = |keycode: Keycode, state| {
            client.send(
                &keyboard,
                wl_keyboard::Event::Key {
                    serial: 2,
                    time: 0,
                    key: keycode.raw() - MIN_KEYCODE,
                    state: WEnum::Value(state),
                },
            );
            (keys.take(), inserted.take())
        };
        let mut compositor_state = xkb::State::new(&keymap);
        let mut update_modifier = |keycode, key_state, direction| {
            assert_eq!(send_key(keycode, key_state), (Vec::new(), String::new()));
            compositor_state.update_key(keycode, direction);
            client.send(
                &keyboard,
                wl_keyboard::Event::Modifiers {
                    serial: 2,
                    mods_depressed: compositor_state.serialize_mods(xkb::STATE_MODS_DEPRESSED),
                    mods_latched: 0,
                    mods_locked: 0,
                    group: 0,
                },
            );
        };
        let stroke = |key: &str, text: Option<&str>, modifiers, is_held| {
            (
                vec![(
                    Keystroke {
                        key: key.to_owned(),
                        key_char: text.map(str::to_owned),
                        modifiers,
                    },
                    is_held,
                )],
                text.unwrap_or_default().to_owned(),
            )
        };

        use wl_keyboard::KeyState::{Pressed, Released, Repeated};
        use xkb::KeyDirection::{Down, Up};
        let unmodified = Modifiers::default();
        let unfinished_repeat = stroke("'", None, unmodified, true);
        let composed_press = stroke("é", Some("é"), unmodified, false);
        let composed_repeat = stroke("é", Some("é"), unmodified, true);
        for release in [true, false] {
            send_key(compose, Pressed);
            send_key(compose, Released);
            // Смена модификаторов не вставляет текст из незавершённой последовательности.
            assert_eq!(
                send_key(apostrophe, Pressed),
                stroke("'", None, unmodified, false)
            );
            assert_eq!(send_key(apostrophe, Repeated), unfinished_repeat);
            update_modifier(shift, Pressed, Down);
            assert_eq!(send_key(apostrophe, Repeated), unfinished_repeat);
            update_modifier(shift, Released, Up);
            update_modifier(control, Pressed, Down);
            assert!(send_key(apostrophe, Repeated).1.is_empty());
            update_modifier(control, Released, Up);
            send_key(apostrophe, Released);
            assert_eq!(send_key(e, Pressed), composed_press);
            assert_eq!(send_key(e, Repeated), composed_repeat);
            update_modifier(control, Pressed, Down);
            assert_eq!(
                send_key(e, Repeated),
                stroke("e", None, Modifiers::control(), true)
            );
            update_modifier(control, Released, Up);
            assert_eq!(send_key(e, Repeated), composed_repeat);
            if release {
                send_key(e, Released);
            } else {
                client.send(
                    &keyboard,
                    wl_keyboard::Event::Leave {
                        serial: 3,
                        surface: window.0.surface(),
                    },
                );
                enter();
            }
            // The next press went to an input method, which passes on only the repeats.
            assert_eq!(
                send_key(e, Repeated),
                stroke("e", Some("e"), unmodified, true)
            );
        }

        update_modifier(altgr, Pressed, Down);
        assert!(send_key(apostrophe, Pressed).1.is_empty());
        update_modifier(altgr, Released, Up);
        assert!(send_key(apostrophe, Repeated).1.is_empty());
        send_key(apostrophe, Released);
        assert_eq!(send_key(e, Pressed), composed_press);
        assert_eq!(send_key(e, Repeated), composed_repeat);
        send_key(e, Released);
    }

    #[test]
    fn modifiers_are_released_when_the_keyboard_leaves() {
        const CONTROL: u32 = 1 << 2;

        let client = TestClient::connect();
        let backend = client.connection().backend().downgrade();
        let keyboard = client.enable_keyboard();
        let keymap = TEST_KEYMAP.as_bytes();
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(keymap),
                size: keymap.len() as u32,
            },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::Modifiers {
                serial: 1,
                mods_depressed: CONTROL,
                mods_latched: 0,
                mods_locked: 0,
                group: 0,
            },
        );
        assert_eq!(client.state().modifiers, Modifiers::control());

        client.send(
            &keyboard,
            wl_keyboard::Event::Leave {
                serial: 2,
                surface: wl_surface::WlSurface::inert(backend),
            },
        );
        assert_eq!(client.state().modifiers, Modifiers::default());
    }

    #[test]
    fn a_window_that_loses_the_keyboard_reports_held_modifiers_as_released() {
        const CONTROL: u32 = 1 << 2;

        let client = TestClient::connect();
        let keyboard = client.enable_keyboard();
        let keymap = TEST_KEYMAP.as_bytes();
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(keymap),
                size: keymap.len() as u32,
            },
        );
        let windows = [client.open_window(), client.open_window()];
        let reports = windows.each_ref().map(|window| {
            let reports = Rc::new(RefCell::new(Vec::new()));
            window.on_input(Box::new({
                let reports = reports.clone();
                move |input| {
                    match input {
                        PlatformInput::ModifiersChanged(event) => {
                            reports.borrow_mut().push(event.modifiers);
                        }
                        PlatformInput::MouseExited(event) => {
                            reports.borrow_mut().push(event.modifiers);
                        }
                        _ => {}
                    }
                    gpui::DispatchEventResult::default()
                }
            }));
            reports
        });
        let set_modifiers = |mods_depressed| {
            let modifiers = wl_keyboard::Event::Modifiers {
                serial: 1,
                mods_depressed,
                mods_latched: 0,
                mods_locked: 0,
                group: 0,
            };
            client.send(&keyboard, modifiers);
        };
        let enter = |window: &WaylandWindow, mods_depressed| {
            let enter = wl_keyboard::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                keys: Vec::new(),
            };
            client.send(&keyboard, enter);
            set_modifiers(mods_depressed);
        };
        let leave = |window: &WaylandWindow| {
            let surface = window.0.surface();
            client.send(&keyboard, wl_keyboard::Event::Leave { serial: 1, surface });
        };

        enter(&windows[0], CONTROL);
        leave(&windows[0]);
        enter(&windows[1], CONTROL);
        let (held, released) = (Modifiers::control(), Modifiers::default());
        assert_eq!(*reports[0].borrow(), [held, released]);
        assert_eq!(*reports[1].borrow(), [held]);

        // The pointer can still pass over the first window.
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        let surface = windows[0].0.surface();
        let enter_pointer = wl_pointer::Event::Enter {
            serial: 1,
            surface: surface.clone(),
            surface_x: 30.0,
            surface_y: 40.0,
        };
        client.send(&pointer, enter_pointer);
        client.send(&pointer, wl_pointer::Event::Leave { serial: 1, surface });
        assert_eq!(reports[0].borrow_mut().pop(), Some(released));
        assert_eq!(*reports[0].borrow(), [held, released]);

        // A dialog of the app can take the keyboard too. Until then, the release of a modifier must
        // not run a key binding behind the dialog.
        let dialog = client.open_window_of_kind(WindowKind::Dialog, Some(&windows[1]));
        windows[1].0.add_child(dialog.0.surface().id(), true);
        set_modifiers(0);
        assert_eq!(*reports[1].borrow(), [held]);
        leave(&windows[1]);
        assert_eq!(*reports[1].borrow(), [held, released]);

        // Without held modifiers there is nothing to release.
        enter(&windows[0], 0);
        leave(&windows[0]);
        assert_eq!(*reports[0].borrow(), [held, released, released]);
    }

    #[test]
    fn a_dead_key_is_dropped_when_its_window_closes() {
        let client = TestClient::connect();
        let backend = client.connection().backend().downgrade();
        let keyboard = client.enable_keyboard();
        let context = new_xkb_context().expect("xkb context");
        let table = xkb::compose::Table::new_from_buffer(
            &context,
            "<dead_acute> <e> : \"é\"\n",
            "C",
            xkb::compose::FORMAT_TEXT_V1,
            xkb::compose::COMPILE_NO_FLAGS,
        )
        .expect("test compose table");
        let mut compose = xkb::compose::State::new(&table, xkb::compose::STATE_NO_FLAGS);
        compose.feed(xkb::Keysym::dead_acute);
        {
            let mut state = client.wayland.0.borrow_mut();
            state.compose_state = Some(compose);
            state.pre_edit_text = Some("´".to_owned());
        }

        // The client no longer knows the surface of a window it closed.
        client.send(
            &keyboard,
            wl_keyboard::Event::Leave {
                serial: 1,
                surface: wl_surface::WlSurface::inert(backend),
            },
        );

        let state = client.state();
        assert_eq!(state.pre_edit_text, None);
        let compose = state.compose_state.as_ref().expect("compose state");
        assert_eq!(compose.status(), xkb::compose::Status::Nothing);
    }

    #[test]
    fn a_new_keymap_keeps_the_modifiers_and_the_layout() {
        const SHIFT: u32 = 1 << 0;
        const CONTROL: u32 = 1 << 2;
        const DIGIT_6: Keycode = Keycode::new(15);
        const LETTER_A: Keycode = Keycode::new(38);

        let client = TestClient::connect();
        let keyboard = client.enable_keyboard();
        let send_keymap = || {
            let keymap = TWO_LAYOUT_KEYMAP.as_bytes();
            client.send(
                &keyboard,
                wl_keyboard::Event::Keymap {
                    format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                    fd: keymap_file(keymap),
                    size: keymap.len() as u32,
                },
            );
        };
        // The keysyms that the keys type, and the name of the layout.
        let keyboard_state = || {
            let state = client.state();
            let keymap_state = state.keymap_state.as_ref().expect("a keymap");
            (
                keymap_state.key_get_one_sym(DIGIT_6),
                keymap_state.key_get_one_sym(LETTER_A),
                state.keyboard_layout.name().to_owned(),
            )
        };
        let shifted_russian = (
            xkb::Keysym::asciicircum,
            xkb::Keysym::Cyrillic_EF,
            "Russian".to_owned(),
        );

        send_keymap();
        client.send(
            &keyboard,
            wl_keyboard::Event::Modifiers {
                serial: 1,
                mods_depressed: SHIFT | CONTROL,
                mods_latched: 0,
                mods_locked: 0,
                group: 1,
            },
        );
        assert_eq!(keyboard_state(), shifted_russian);

        // The user leaves a text field, so an input method hands the keyboard back while
        // Ctrl+Shift is still held. No event about the modifiers follows, as they didn't change.
        send_keymap();
        assert_eq!(keyboard_state(), shifted_russian);
        assert_eq!(client.state().modifiers, Modifiers::control_shift());
    }

    #[test]
    fn the_compose_table_is_loaded_for_the_first_key_that_can_use_it() {
        let client = TestClient::connect();
        let window = client.open_window();
        let keyboard = client.enable_keyboard();
        let context = xkb::Context::new(xkb::CONTEXT_NO_ENVIRONMENT_NAMES);
        let keymap = xkb::Keymap::new_from_names(
            &context,
            "",
            "pc105",
            "us",
            "intl",
            None,
            xkb::COMPILE_NO_FLAGS,
        )
        .expect("keymap");
        let keycode = |name: &str| keymap.key_by_name(name).expect("key").raw() - MIN_KEYCODE;
        let keymap_text = keymap.get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1);
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(keymap_text.as_bytes()),
                size: keymap_text.len() as u32,
            },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                keys: Vec::new(),
            },
        );
        let press = |key| {
            client.send(
                &keyboard,
                wl_keyboard::Event::Key {
                    serial: 2,
                    time: 0,
                    key,
                    state: WEnum::Value(wl_keyboard::KeyState::Pressed),
                },
            );
        };

        assert!(client.state().compose_state.is_none());
        press(keycode("LFSH"));
        assert!(client.state().compose_state.is_none());

        // The very first key is a dead one, and the next completes its sequence.
        press(keycode("AC11"));
        assert_eq!(client.state().pre_edit_text.as_deref(), Some("´"));
        press(keycode("AD03"));
        let state = client.state();
        assert_eq!(state.pre_edit_text, None);
        let compose = state.compose_state.as_ref().expect("compose state");
        assert_eq!(compose.utf8().as_deref(), Some("é"));
    }

    // An app can move the focus or replace the text with a shortcut. That doesn't end the sequence.
    #[gpui::test]
    fn an_accent_is_dropped_with_the_text_that_shows_it(cx: &mut TestAppContext) {
        let client = TestClient::connect();
        let (mut window, first, _) = text_field(&client, cx);
        let keyboard = client.state().wl_keyboard.clone().expect("keyboard");
        let context = xkb::Context::new(xkb::CONTEXT_NO_ENVIRONMENT_NAMES);
        let flags = xkb::COMPILE_NO_FLAGS;
        let keymap = xkb::Keymap::new_from_names(&context, "", "pc105", "us", "intl", None, flags)
            .expect("keymap");
        let keymap_text = keymap.get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1);
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(keymap_text.as_bytes()),
                size: keymap_text.len() as u32,
            },
        );
        let press = |name: &str| {
            let keycode = keymap.key_by_name(name).expect("key").raw();
            client.send(
                &keyboard,
                wl_keyboard::Event::Key {
                    serial: 2,
                    time: 0,
                    key: keycode - MIN_KEYCODE,
                    state: WEnum::Value(wl_keyboard::KeyState::Pressed),
                },
            );
        };
        let (dead_acute, e) = ("AC11", "AD03");

        press(dead_acute);
        assert_eq!(first.0.borrow().text, "´");
        let second = TextField::default();
        window.set_input_handler(input_handler(&second, cx));
        press(e);
        assert_eq!(second.0.borrow().text, "e");

        press(dead_acute);
        press(e);
        assert_eq!(second.0.borrow().text, "eé");

        press(dead_acute);
        *second.0.borrow_mut() = Default::default();
        press(e);
        assert_eq!(second.0.borrow().text, "e");
    }

    #[test]
    fn a_new_keymap_keeps_a_dead_key() {
        let client = TestClient::connect();
        let keyboard = client.enable_keyboard();
        let context = new_xkb_context().expect("xkb context");
        let table = xkb::compose::Table::new_from_buffer(
            &context,
            "<dead_acute> <e> : \"é\"\n",
            "C",
            xkb::compose::FORMAT_TEXT_V1,
            xkb::compose::COMPILE_NO_FLAGS,
        )
        .expect("test compose table");
        let mut compose = xkb::compose::State::new(&table, xkb::compose::STATE_NO_FLAGS);
        compose.feed(xkb::Keysym::dead_acute);
        client.wayland.0.borrow_mut().compose_state = Some(compose);

        // Sent when the user turns to another keyboard, for example.
        let keymap = TEST_KEYMAP.as_bytes();
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(keymap),
                size: keymap.len() as u32,
            },
        );

        let mut state = client.wayland.0.borrow_mut();
        let compose = state.compose_state.as_mut().expect("compose state");
        compose.feed(xkb::Keysym::e);
        assert_eq!(compose.utf8().as_deref(), Some("é"));
    }

    #[test]
    fn reads_keymap_up_to_its_nul_terminator() {
        let context = new_xkb_context().expect("xkb context");
        let expected = xkb::Keymap::new_from_string(
            &context,
            TEST_KEYMAP.to_owned(),
            xkb::KEYMAP_FORMAT_TEXT_V1,
            KEYMAP_COMPILE_NO_FLAGS,
        )
        .expect("test keymap")
        .get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1);

        for trailing_nul_bytes in [0, 1, 3] {
            let mut contents = TEST_KEYMAP.as_bytes().to_vec();
            contents.resize(contents.len() + trailing_nul_bytes, 0);
            let keymap = keymap_from_fd(&context, keymap_file(&contents), contents.len())
                .unwrap_or_else(|error| panic!("{trailing_nul_bytes} NUL bytes: {error:#}"));
            assert_eq!(
                keymap.get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1),
                expected,
                "{trailing_nul_bytes} NUL bytes"
            );
        }
    }

    #[test]
    fn a_keyboard_without_a_usable_keymap_is_ignored() {
        let unusable = b"not a keymap";
        for format in [
            wl_keyboard::KeymapFormat::NoKeymap,
            wl_keyboard::KeymapFormat::XkbV1,
        ] {
            let client = TestClient::connect();
            let keyboard = client.enable_keyboard();
            client.send(
                &keyboard,
                wl_keyboard::Event::Keymap {
                    format: WEnum::Value(format),
                    fd: keymap_file(unusable),
                    size: unusable.len() as u32,
                },
            );
            client.send(
                &keyboard,
                wl_keyboard::Event::Modifiers {
                    serial: 1,
                    mods_depressed: 1,
                    mods_latched: 0,
                    mods_locked: 0,
                    group: 0,
                },
            );
            assert_eq!(client.state().modifiers, Modifiers::default(), "{format:?}");
        }
    }

    #[derive(Clone, Default)]
    struct FakeDataOffer {
        requests: Rc<RefCell<Vec<&'static str>>>,
    }

    impl FileDragDataOffer for FakeDataOffer {
        fn finish(&self) {
            self.requests.borrow_mut().push("finish");
        }

        fn destroy(&self) {
            self.requests.borrow_mut().push("destroy");
        }
    }

    fn drag_state() -> DragState<FakeDataOffer, &'static str> {
        DragState {
            phase: DragPhase::Idle,
            position: Point::default(),
            previous_drop: None,
        }
    }

    fn file_drag_paths() -> gpui::ExternalPaths {
        gpui::ExternalPaths(vec![PathBuf::from("/tmp/file")].into())
    }

    #[test]
    fn a_promised_file_is_written_as_the_source_sends_it() {
        let files = || {
            PromisedFiles::new([gpui::PromisedFile {
                name: "a.pdf".into(),
                is_directory: false,
            }])
            .unwrap()
        };
        let bytes: Vec<u8> = (0..300_000).map(|at| at as u8).collect();
        let mut pipe = Pipe::new().unwrap();
        let source = std::thread::spawn({
            let bytes = bytes.clone();
            move || pipe.write.write_all(&bytes).unwrap()
        });
        let promised = files();
        write_promised_file(pipe.read, &promised).unwrap();
        source.join().unwrap();
        let events = promised.deliver(Point::default());
        let [FileDropEvent::PromiseSubmit { paths, .. }] = &events[..] else {
            panic!("unexpected events: {events:?}");
        };
        assert!(std::fs::read(&paths.paths()[0]).unwrap() == bytes);
        std::fs::remove_dir_all(paths.paths()[0].parent().unwrap()).unwrap();

        let refused = Pipe::new().unwrap();
        drop(refused.write);
        let promised = files();
        assert!(write_promised_file(refused.read, &promised).is_err());
        let folder = promised.folder().to_owned();
        drop(promised);
        assert!(!folder.exists());
    }

    #[test]
    fn dropped_content_is_taken_once_and_confirmed_later() {
        let types = [(
            "text/plain".to_owned(),
            crate::linux::dropped_content::ContentFormat::Text,
        )];
        let content = || DragContent::Entries(types.to_vec());
        let [enter, drop] = [point(px(1.), px(2.)), point(px(3.), px(4.))];
        let entered = |event| {
            matches!(event, FileDropEvent::ContentEntered { position, kinds }
                if position == enter && kinds.text && !kinds.image)
        };

        let mut drag = drag_state();
        let offer = FakeDataOffer::default();
        drag.position = enter;
        let (window, event) = drag.enter_content(offer.clone(), "A", content());
        assert!(window == "A" && entered(event));
        assert!(drag.handle_motion(drop).is_some());
        let (dropped, delivered) = drag.take_dropped_content().expect("a drop");
        assert_eq!((dropped.window, dropped.position), ("A", drop));
        assert!(matches!(dropped.content, DragContent::Entries(entries) if entries == types));
        assert!(drag.take_dropped_content().is_none());
        assert!(drag.handle_leave().is_none());
        // Files that are dragged meanwhile wait for it.
        let mut wait = drag.previous_drop.clone().expect("a pending drop");
        assert!((&mut wait).now_or_never().is_none());
        delivered.send(()).unwrap();
        assert!(wait.now_or_never().is_some());
        assert!(offer.requests.borrow().is_empty());

        // The URI list of a web page has no files. The drag can be over by the time it arrives.
        let read = drag.begin_uri_read(enter);
        let after = |drag: &mut DragState<_, _>, read| {
            drag.enter_content_after_read(read, offer.clone(), "A", content())
        };
        let Some(ContentDrag::Entered(_, event)) = after(&mut drag, &read) else {
            panic!("the content is over the window");
        };
        assert!(entered(event));
        let read = drag.begin_uri_read(enter);
        drag.handle_motion(drop);
        assert!(drag.take_dropped_content().is_none());
        assert!(drag.handle_drop().is_none());
        assert!(matches!(after(&mut drag, &read),
            Some(ContentDrag::Dropped(dropped)) if dropped.position == drop));
        assert!(offer.requests.borrow().is_empty());
        let read = drag.begin_uri_read(enter);
        assert!(drag.handle_leave().is_none());
        drag.begin_uri_read(enter);
        assert!(after(&mut drag, &read).is_none());
        assert_eq!(*offer.requests.borrow(), ["destroy"]);

        // Files are not content.
        let read = drag.begin_uri_read(enter);
        drag.complete_uri_read(&read, offer.clone(), "A", Some(file_drag_paths()));
        assert!(drag.take_dropped_content().is_none());
        assert!(drag.handle_drop().is_some());
    }

    #[test]
    fn entering_a_blocked_window_restores_the_arrow_before_motion() {
        let cursor = |globals| {
            let client = TestClient::connect_with(globals, &[]);
            let seat = client.state().wl_seat.clone();
            client.send(
                &seat,
                wl_seat::Event::Capabilities {
                    capabilities: WEnum::Value(wl_seat::Capability::Pointer),
                },
            );
            let pointer = client.state().wl_pointer.clone().expect("pointer");
            let parent = client.open_window();
            let dialog = client.open_window();
            parent.0.add_child(dialog.0.surface().id(), true);
            let enter = |window: &WaylandWindow, serial| {
                client.send(
                    &pointer,
                    wl_pointer::Event::Enter {
                        serial,
                        surface: window.0.surface(),
                        surface_x: 15.,
                        surface_y: 20.,
                    },
                );
            };
            enter(&dialog, 1);
            client.wayland.set_cursor_style(CursorStyle::IBeam);
            assert_eq!(client.state().cursor_style, Some(CursorStyle::IBeam));
            client.send(
                &pointer,
                wl_pointer::Event::Leave {
                    serial: 2,
                    surface: dialog.0.surface(),
                },
            );
            enter(&parent, 3);
            let on_enter = client.state().cursor_style;
            client.send(
                &pointer,
                wl_pointer::Event::Motion {
                    time: 1,
                    surface_x: 16.,
                    surface_y: 20.,
                },
            );
            let on_motion = client.state().cursor_style;
            [on_enter, on_motion]
        };
        const SHAPE: RegistryEvent = RegistryEvent::Global(6, "wp_cursor_shape_manager_v1", 1);
        assert_eq!(
            [cursor(&[SHAPE]), cursor(&[])],
            [[Some(CursorStyle::Arrow); 2]; 2]
        );
    }

    #[test]
    fn only_the_last_of_the_queued_pointer_moves_is_handled() {
        const BTN_LEFT: u32 = 0x110;

        let mut client = TestClient::connect();
        let window = client.open_window();
        let inputs = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let inputs = inputs.clone();
            move |input| {
                let (kind, position) = match input {
                    PlatformInput::MouseMove(event) => ("move", event.position),
                    PlatformInput::MouseDown(event) => ("press", event.position),
                    PlatformInput::MouseUp(event) => ("release", event.position),
                    _ => return Default::default(),
                };
                inputs.borrow_mut().push((kind, f32::from(position.x)));
                Default::default()
            }
        }));
        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Pointer),
            },
        );
        let pointer = client.state().wl_pointer.clone().expect("pointer");
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 10.,
                surface_y: 20.,
            },
        );
        assert_eq!(inputs.take(), [("move", 10.)]);

        let frame = || (wl_pointer::EVT_FRAME_OPCODE, vec![]);
        let motion = |x: u32| (wl_pointer::EVT_MOTION_OPCODE, vec![0, x << 8, 20 << 8]);
        let button = |serial, state: wl_pointer::ButtonState| {
            let arguments = vec![serial, 0, BTN_LEFT, state as u32];
            (wl_pointer::EVT_BUTTON_OPCODE, arguments)
        };
        client.emit_together(
            pointer.id().protocol_id(),
            &[
                motion(20),
                frame(),
                motion(30),
                frame(),
                button(2, wl_pointer::ButtonState::Pressed),
                frame(),
                motion(40),
                frame(),
                motion(50),
                frame(),
                button(3, wl_pointer::ButtonState::Released),
                frame(),
                motion(60),
                frame(),
            ],
        );
        let expected = [
            ("move", 30.),
            ("press", 30.),
            ("move", 50.),
            ("release", 50.),
            ("move", 60.),
        ];
        assert_eq!(inputs.take(), expected);
    }

    #[test]
    fn a_release_has_the_click_count_of_its_own_press() {
        use wl_pointer::ButtonState::{Pressed, Released};
        const BTN_LEFT: u32 = 0x110;
        const BTN_RIGHT: u32 = 0x111;

        let client = TestClient::connect();
        let window = client.open_window();
        let released = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let released = released.clone();
            move |input| {
                if let PlatformInput::MouseUp(event) = input {
                    released
                        .borrow_mut()
                        .push((event.button, event.click_count));
                }
                gpui::DispatchEventResult::default()
            }
        }));

        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 30.0,
                surface_y: 40.0,
            },
        );
        for (button, state) in [
            (BTN_LEFT, Pressed),
            (BTN_LEFT, Released),
            (BTN_LEFT, Pressed),
            (BTN_RIGHT, Pressed),
            (BTN_LEFT, Released),
            (BTN_RIGHT, Released),
        ] {
            client.send(
                &pointer,
                wl_pointer::Event::Button {
                    serial: 2,
                    time: 0,
                    button,
                    state: WEnum::Value(state),
                },
            );
        }

        assert_eq!(
            *released.borrow(),
            [
                (MouseButton::Left, 1),
                (MouseButton::Left, 2),
                (MouseButton::Right, 1),
            ]
        );
    }

    #[test]
    fn clicks_count_by_when_they_were_made() {
        use wl_pointer::ButtonState::{Pressed, Released};
        const BTN_LEFT: u32 = 0x110;

        let client = TestClient::connect();
        let window = client.open_window();
        let counts = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let counts = counts.clone();
            move |input| {
                if let PlatformInput::MouseDown(event) = input {
                    counts.borrow_mut().push(event.click_count);
                }
                gpui::DispatchEventResult::default()
            }
        }));

        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 30.0,
                surface_y: 40.0,
            },
        );
        // All of them waited for a slow frame and are handled at once.
        for time in [1_000, 1_800, 2_100] {
            for state in [Pressed, Released] {
                client.send(
                    &pointer,
                    wl_pointer::Event::Button {
                        serial: 2,
                        time,
                        button: BTN_LEFT,
                        state: WEnum::Value(state),
                    },
                );
            }
        }

        assert_eq!(*counts.borrow(), [1, 1, 2]);
    }

    #[test]
    fn the_desktop_decides_how_long_a_double_click_takes() {
        use wl_pointer::ButtonState::{Pressed, Released};
        const BTN_LEFT: u32 = 0x110;

        let client = TestClient::connect();
        let window = client.open_window();
        let counts = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let counts = counts.clone();
            move |input| {
                if let PlatformInput::MouseDown(event) = input {
                    counts.borrow_mut().push(event.click_count);
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 30.0,
                surface_y: 40.0,
            },
        );
        let click_at = |times: [u32; 3]| {
            for time in times {
                for state in [Pressed, Released] {
                    client.send(
                        &pointer,
                        wl_pointer::Event::Button {
                            serial: 2,
                            time,
                            button: BTN_LEFT,
                            state: WEnum::Value(state),
                        },
                    );
                }
            }
        };

        click_at([0, 800, 1500]);
        WaylandClientStatePtr(Rc::downgrade(&client.wayland.0))
            .set_double_click_interval(Duration::from_millis(1000));
        click_at([10_000, 10_800, 11_500]);
        assert_eq!(*counts.borrow(), [1, 1, 1, 1, 2, 3]);
    }

    #[test]
    fn only_the_window_under_the_pointer_has_the_mouse_position() {
        let client = TestClient::connect();
        let [window, other] = [client.open_window(), client.open_window()];
        let is_over = |window: &WaylandWindow| window.bounds().contains(&window.mouse_position());
        // No window hovers what is in its top left corner before the pointer comes.
        assert_eq!([is_over(&window), is_over(&other)], [false, false]);

        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 30.0,
                surface_y: 40.0,
            },
        );
        assert_eq!(window.mouse_position(), point(px(30.), px(40.)));
        assert!(!is_over(&other));

        client.send(
            &pointer,
            wl_pointer::Event::Leave {
                serial: 2,
                surface: window.0.surface(),
            },
        );
        assert_eq!([is_over(&window), is_over(&other)], [false, false]);
    }

    #[test]
    fn pointer_enter_and_leave_update_window_hover_state() {
        let client = TestClient::connect();
        let window = client.open_window();
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());

        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 30.0,
                surface_y: 40.0,
            },
        );
        assert!(window.is_hovered());

        client.send(
            &pointer,
            wl_pointer::Event::Leave {
                serial: 2,
                surface: window.0.surface(),
            },
        );
        assert!(!window.is_hovered());
    }

    #[test]
    fn the_pointer_leaves_a_window_blocked_by_a_dialog() {
        let client = TestClient::connect();
        let [window, dialog] = [client.open_window(), client.open_window()];
        let exits = Rc::new(Cell::new(0));
        window.on_input(Box::new({
            let exits = exits.clone();
            move |input| {
                if let PlatformInput::MouseExited(_) = input {
                    exits.set(exits.get() + 1);
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 30.0,
                surface_y: 40.0,
            },
        );

        window.0.add_child(dialog.0.surface().id(), true);
        client.send(
            &pointer,
            wl_pointer::Event::Leave {
                serial: 2,
                surface: window.0.surface(),
            },
        );

        assert_eq!(exits.get(), 1);
    }

    #[test]
    fn scrolling_without_an_axis_source_is_not_taken_for_a_wheel() {
        let client = TestClient::connect();
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        let axis = || wl_pointer::Event::Axis {
            time: 0,
            axis: WEnum::Value(wl_pointer::Axis::VerticalScroll),
            value: 10.0,
        };

        client.send(&pointer, axis());
        assert!(client.state().continuous_scroll_delta.is_some());
        client.send(&pointer, wl_pointer::Event::Frame);

        // A wheel's source describes only its own frame.
        client.send(
            &pointer,
            wl_pointer::Event::AxisSource {
                axis_source: WEnum::Value(AxisSource::Wheel),
            },
        );
        client.send(&pointer, wl_pointer::Event::Frame);
        assert!(client.state().axis_source.is_none());
    }

    #[test]
    fn trackpad_scroll_ends_only_when_both_axes_stop() {
        use wl_pointer::{Axis, Event};

        let client = TestClient::connect();
        let window = client.open_window();
        let scrolls = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let scrolls = scrolls.clone();
            move |input| {
                if let PlatformInput::Scroll(event) = input {
                    let ScrollDelta::Pixels(delta) = event.delta else {
                        panic!("expected pixel scrolling")
                    };
                    scrolls.borrow_mut().push((event.touch_phase, delta));
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        let send = |event| client.send(&pointer, event);
        send(Event::Enter {
            serial: 1,
            surface: window.0.surface(),
            surface_x: 20.,
            surface_y: 30.,
        });
        send(Event::Frame);
        let source = |source| Event::AxisSource {
            axis_source: WEnum::Value(source),
        };
        let finger = || source(AxisSource::Finger);
        let x = WEnum::Value(Axis::HorizontalScroll);
        let y = WEnum::Value(Axis::VerticalScroll);
        let motion = |axis| Event::Axis {
            time: 0,
            axis,
            value: 2.,
        };
        let stop = |axis| Event::AxisStop { time: 0, axis };
        let frame = |events: Vec<Event>| {
            for event in events {
                send(event);
            }
            send(Event::Frame);
            scrolls.take()
        };
        let diagonal = || {
            assert_eq!(
                frame(vec![finger(), motion(x), motion(y)]),
                [(TouchPhase::Moved, point(px(-6.), px(-6.)))]
            );
        };
        let horizontal = (TouchPhase::Moved, point(px(-6.), px(0.)));
        let vertical = (TouchPhase::Moved, point(px(0.), px(-6.)));
        let ended = (TouchPhase::Ended, Point::default());
        diagonal();
        let moving_x = frame(vec![finger(), motion(x), stop(y)]);
        let lift_x = frame(vec![finger(), stop(x)]);
        diagonal();
        let moving_y = frame(vec![finger(), stop(x), motion(y)]);
        let lift_y = frame(vec![stop(y), finger()]);
        diagonal();
        let lift_both = frame(vec![finger(), stop(x), stop(y)]);
        assert_eq!(
            [moving_x, lift_x, moving_y, lift_y, lift_both],
            [[horizontal], [ended], [vertical], [ended], [ended]]
        );
        assert!(frame(vec![finger(), stop(y)]).is_empty());
        assert!(frame(vec![source(AxisSource::Wheel), stop(y)]).is_empty());
        assert!(frame(vec![stop(y)]).is_empty());
    }

    #[test]
    fn a_touchpad_scroll_is_cancelled_when_the_pointer_leaves() {
        use wl_pointer::Event;

        let client = TestClient::connect();
        let window = client.open_window();
        let heard = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let heard = heard.clone();
            move |input| {
                match input {
                    PlatformInput::Scroll(event) => {
                        heard.borrow_mut().push(Some(event.touch_phase));
                    }
                    PlatformInput::MouseExited(_) => heard.borrow_mut().push(None),
                    _ => {}
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        let scroll = |events: Vec<(AxisSource, Event)>| {
            client.send(
                &pointer,
                Event::Enter {
                    serial: 1,
                    surface: window.0.surface(),
                    surface_x: 20.,
                    surface_y: 30.,
                },
            );
            for (source, event) in events {
                let axis_source = WEnum::Value(source);
                client.send(&pointer, Event::AxisSource { axis_source });
                client.send(&pointer, event);
                client.send(&pointer, Event::Frame);
            }
            let surface = window.0.surface();
            client.send(&pointer, Event::Leave { serial: 2, surface });
            heard.take()
        };
        let axis = WEnum::Value(wl_pointer::Axis::VerticalScroll);
        let motion = || Event::Axis {
            time: 0,
            axis,
            value: 2.,
        };
        let stop = Event::AxisStop { time: 0, axis };
        let [moved, ended, cancelled] =
            [TouchPhase::Moved, TouchPhase::Ended, TouchPhase::Cancelled].map(Some);
        let left = None;

        let fingers = scroll(vec![(AxisSource::Finger, motion())]);
        assert_eq!(fingers, [moved, cancelled, left]);
        let lifted = scroll(vec![
            (AxisSource::Finger, motion()),
            (AxisSource::Finger, stop),
        ]);
        assert_eq!(lifted, [moved, ended, left]);
        let wheel = scroll(vec![(AxisSource::Wheel, motion())]);
        assert_eq!(wheel, [moved, left]);
        let both = scroll(vec![
            (AxisSource::Finger, motion()),
            (AxisSource::Wheel, motion()),
        ]);
        assert_eq!(both, [moved, moved, cancelled, left]);
    }

    #[test]
    fn wheels_scroll_by_their_steps_or_else_by_the_distance() {
        let source = |source| wl_pointer::Event::AxisSource {
            axis_source: WEnum::Value(source),
        };
        let vertical = WEnum::Value(wl_pointer::Axis::VerticalScroll);
        let distance = || wl_pointer::Event::Axis {
            time: 0,
            axis: vertical,
            value: 15.0,
        };
        let step = || wl_pointer::Event::AxisValue120 {
            axis: vertical,
            value120: 120,
        };
        let pixels = Some(ScrollDelta::Pixels(point(px(0.0), px(-45.0))));
        let lines = Some(ScrollDelta::Lines(point(0.0, -SCROLL_LINES)));

        for (events, expected) in [
            (vec![source(AxisSource::Wheel), distance()], pixels),
            (vec![distance(), source(AxisSource::Wheel)], pixels),
            (vec![source(AxisSource::Wheel), step(), distance()], lines),
            (vec![distance(), step(), source(AxisSource::Wheel)], lines),
            (vec![step(), distance()], lines),
            (vec![source(AxisSource::Finger), distance()], pixels),
        ] {
            let client = TestClient::connect();
            let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
            let description = format!("{events:?}");
            for event in events {
                client.send(&pointer, event);
            }
            let mut state = client.wayland.0.borrow_mut();
            let axis_source = state.axis_source.take();
            let delta = state.take_scroll_delta(axis_source);
            assert_eq!(
                format!("{delta:?}"),
                format!("{expected:?}"),
                "{description}"
            );
        }
    }

    fn collect_drag_events(files: DragFiles<FakeDataOffer>) -> Vec<FileDropEvent> {
        let mut events = Vec::new();
        files.dispatch(|event| {
            events.push(event);
            true
        });
        events
    }

    #[test]
    fn closing_the_window_in_enter_does_not_confirm_a_delayed_drop() {
        let mut drag = drag_state();
        let offer = FakeDataOffer::default();
        let read = drag.begin_uri_read(Point::default());
        assert!(drag.handle_drop().is_none());
        let (_, files) = drag
            .complete_uri_read(&read, offer.clone(), "A", Some(file_drag_paths()))
            .expect("список файлов");
        let mut window_open = true;
        files.dispatch(|event| {
            if !window_open {
                return false;
            }
            assert!(matches!(event, FileDropEvent::Entered { .. }));
            window_open = false;
            true
        });
        assert!(!window_open);
        assert_eq!(*offer.requests.borrow(), ["destroy"]);
    }

    #[test]
    fn motion_during_uri_read_updates_enter_and_drop_positions() {
        let mut drag = drag_state();
        let read = drag.begin_uri_read(point(px(120.), px(180.)));
        let latest = point(px(460.), px(180.));
        assert!(drag.handle_motion(latest).is_none());

        let (_, files) = drag
            .complete_uri_read(
                &read,
                FakeDataOffer::default(),
                "window A",
                Some(file_drag_paths()),
            )
            .expect("expected enter after the file list arrived");
        let events = collect_drag_events(files);
        assert!(
            matches!(events.as_slice(), [FileDropEvent::Entered { position, .. }] if *position == latest)
        );
        let Some((_, PlatformInput::FileDrop(FileDropEvent::Submit { position }))) =
            drag.handle_drop()
        else {
            panic!("expected a drop");
        };
        assert_eq!(position, latest);
    }

    #[test]
    fn leave_discards_pending_drag_uri_read() {
        let mut drag = drag_state();
        let data_offer = FakeDataOffer::default();
        let read = drag.begin_uri_read(Point::default());

        assert!(drag.handle_leave().is_none());
        assert!(drag.handle_drop().is_none());
        assert!(
            drag.complete_uri_read(
                &read,
                data_offer.clone(),
                "window A",
                Some(file_drag_paths())
            )
            .is_none()
        );
        assert_eq!(*data_offer.requests.borrow(), ["destroy"]);
        assert!(matches!(drag.phase, DragPhase::Idle));
    }

    #[test]
    fn drop_submits_delayed_drag_uri_read_at_drop_position() {
        for leave_before_completion in [false, true] {
            let mut drag = drag_state();
            let data_offer = FakeDataOffer::default();
            let enter = point(px(120.0), px(180.0));
            let drop_position = point(px(460.0), px(180.0));
            let read = drag.begin_uri_read(enter);

            assert!(drag.handle_motion(drop_position).is_none());
            assert!(drag.handle_drop().is_none());
            if leave_before_completion {
                assert!(drag.handle_leave().is_none());
            }
            assert!(drag.handle_motion(enter).is_none());
            assert!(data_offer.requests.borrow().is_empty());

            let (window, files) = drag
                .complete_uri_read(
                    &read,
                    data_offer.clone(),
                    "window A",
                    Some(file_drag_paths()),
                )
                .expect("ожидалась завершённая передача файлов");
            let events = collect_drag_events(files);
            assert_eq!(window, "window A");
            let [
                FileDropEvent::Entered {
                    position: entered,
                    paths,
                },
                FileDropEvent::Submit {
                    position: submitted,
                },
            ] = events.as_slice()
            else {
                panic!("ожидались Entered и Submit, получено {events:?}");
            };
            assert_eq!(paths.0.as_slice(), [PathBuf::from("/tmp/file")]);
            assert_eq!(*entered, drop_position);
            assert_eq!(*submitted, drop_position);
            assert_eq!(*data_offer.requests.borrow(), ["finish", "destroy"]);
            assert!(drag.handle_leave().is_none());
            assert!(drag.handle_drop().is_none());
            assert!(matches!(drag.phase, DragPhase::Idle));
        }
    }

    #[test]
    fn failed_drag_uri_read_after_drop_destroys_offer_without_finish() {
        let mut drag = drag_state();
        let data_offer = FakeDataOffer::default();
        let read = drag.begin_uri_read(Point::default());

        assert!(drag.handle_drop().is_none());
        assert!(drag.handle_leave().is_none());
        assert!(
            drag.complete_uri_read(&read, data_offer.clone(), "window A", None)
                .is_none()
        );
        assert_eq!(*data_offer.requests.borrow(), ["destroy"]);
        assert!(matches!(drag.phase, DragPhase::Idle));
    }

    #[test]
    fn motion_during_a_drag_uri_read_moves_the_drop() {
        let mut drag = drag_state();
        let data_offer = FakeDataOffer::default();
        let enter = point(px(120.0), px(180.0));
        let latest = point(px(460.0), px(180.0));
        let read = drag.begin_uri_read(enter);
        assert!(drag.handle_motion(latest).is_none());

        let (window, files) = drag
            .complete_uri_read(
                &read,
                data_offer.clone(),
                "window A",
                Some(file_drag_paths()),
            )
            .expect("ожидался вход в окно");
        let events = collect_drag_events(files);
        assert_eq!(window, "window A");
        let [FileDropEvent::Entered { position, .. }] = events.as_slice() else {
            panic!("ожидался Entered, получено {events:?}");
        };
        assert_eq!(*position, latest);
        assert!(data_offer.requests.borrow().is_empty());

        let dropped = drag.handle_drop();
        let Some(("window A", PlatformInput::FileDrop(FileDropEvent::Submit { position }))) =
            dropped
        else {
            panic!("ожидался Submit, получено {dropped:?}");
        };
        assert_eq!(position, latest);
        assert_eq!(*data_offer.requests.borrow(), ["finish", "destroy"]);
        assert!(drag.handle_leave().is_none());
        assert!(matches!(drag.phase, DragPhase::Idle));
    }

    #[test]
    fn stale_completion_preserves_newer_drag_destination() {
        let mut drag = drag_state();
        let data_offer_a = FakeDataOffer::default();
        let read_a = drag.begin_uri_read(Point::default());
        assert!(drag.handle_leave().is_none());

        let data_offer_b = FakeDataOffer::default();
        let position_b = point(px(460.0), px(180.0));
        let read_b = drag.begin_uri_read(position_b);
        let (window, files) = drag
            .complete_uri_read(
                &read_b,
                data_offer_b.clone(),
                "window B",
                Some(file_drag_paths()),
            )
            .expect("ожидался вход в новое окно");
        let events = collect_drag_events(files);
        assert_eq!(window, "window B");
        assert!(
            matches!(events.as_slice(), [FileDropEvent::Entered { position, .. }] if *position == position_b)
        );
        assert!(
            drag.complete_uri_read(
                &read_a,
                data_offer_a.clone(),
                "window A",
                Some(file_drag_paths())
            )
            .is_none()
        );

        assert_eq!(*data_offer_a.requests.borrow(), ["destroy"]);
        assert!(data_offer_b.requests.borrow().is_empty());
        assert!(matches!(
            drag.handle_drop(),
            Some(("window B", PlatformInput::FileDrop(FileDropEvent::Submit { position }))) if position == position_b
        ));
        assert_eq!(*data_offer_b.requests.borrow(), ["finish", "destroy"]);
        assert!(matches!(drag.phase, DragPhase::Idle));
    }

    #[test]
    fn new_enter_waits_for_the_previous_drop_without_replacing_it() {
        let mut drag = drag_state();
        let first = point(px(10.), px(20.));
        let second = point(px(90.), px(80.));
        let a = drag.begin_uri_read(first);
        assert!(drag.handle_drop().is_none());
        assert!(drag.handle_leave().is_none());
        let b = drag.begin_uri_read(second);
        let wait = drag.previous_drop.clone().expect("ожидание первого Drop");
        assert!(wait.clone().now_or_never().is_none());
        let offer = FakeDataOffer::default();
        let (window, files) = drag
            .complete_uri_read(&a, offer.clone(), "A", Some(file_drag_paths()))
            .expect("первая передача");
        let events = collect_drag_events(files);
        assert_eq!(window, "A");
        assert!(
            matches!(events.as_slice(), [FileDropEvent::Entered {position: p, ..}, FileDropEvent::Submit {position: q}] if *p == first && *q == first)
        );
        assert_eq!(*offer.requests.borrow(), ["finish", "destroy"]);
        a.delivered
            .take()
            .expect("сигнал")
            .send(())
            .expect("получатель");
        assert_eq!(wait.now_or_never(), Some(Ok(())));
        let (window, files) = drag
            .complete_uri_read(&b, FakeDataOffer::default(), "B", Some(file_drag_paths()))
            .expect("новый перенос");
        let events = collect_drag_events(files);
        assert_eq!(window, "B");
        assert!(
            matches!(events.as_slice(), [FileDropEvent::Entered {position, ..}] if *position == second)
        );
        assert!(drag.handle_leave().is_some());
    }

    #[test]
    fn keys_an_input_method_commits_are_named_like_typed_keys() {
        let client = TestClient::connect();
        let window = client.open_window();
        let keys = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let keys = keys.clone();
            move |input| {
                if let PlatformInput::KeyDown(event) = input {
                    keys.borrow_mut().push(event.keystroke);
                }
                gpui::DispatchEventResult::default()
            }
        }));

        let backend = client.connection().backend().downgrade();
        let keyboard = client.enable_keyboard();
        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                keys: Vec::new(),
            },
        );
        client.wayland.0.borrow_mut().ime_enabled = Some(true);
        let text_input = zwp_text_input_v3::ZwpTextInputV3::inert(backend);

        for (caps_lock, committed, binding) in [
            (false, " ", "space"),
            (false, "G", "shift-g"),
            (false, "g", "g"),
            (false, "?", "?"),
            // Caps Lock types an upper case letter without Shift.
            (true, "G", "g"),
        ] {
            client.wayland.0.borrow_mut().capslock = gpui::Capslock { on: caps_lock };
            client.send(
                &text_input,
                zwp_text_input_v3::Event::CommitString {
                    text: Some(committed.to_owned()),
                },
            );
            client.send(&text_input, zwp_text_input_v3::Event::Done { serial: 0 });

            let binding = Keystroke::parse(binding).expect("a keystroke");
            assert_eq!(
                keys.take(),
                [Keystroke {
                    key_char: Some(committed.to_owned()),
                    ..binding
                }],
                "{committed:?}"
            );
        }
    }

    fn input_handler(field: &TextField, cx: &mut TestAppContext) -> PlatformInputHandler {
        cx.add_window(|_, _| Empty)
            .update(cx, |_, window, cx| {
                PlatformInputHandler::new(window.to_async(cx), Box::new(field.clone()))
            })
            .expect("an input handler")
    }

    /// A focused window with a text field, and the input method of a compositor.
    fn text_field(
        client: &TestClient,
        cx: &mut TestAppContext,
    ) -> (WaylandWindow, TextField, zwp_text_input_v3::ZwpTextInputV3) {
        let mut window = client.open_window();
        let field = TextField::default();
        window.set_input_handler(input_handler(&field, cx));
        client.send(
            &client.enable_keyboard(),
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                keys: Vec::new(),
            },
        );
        client.wayland.0.borrow_mut().ime_enabled = Some(true);
        let backend = client.connection().backend().downgrade();
        let text_input = zwp_text_input_v3::ZwpTextInputV3::inert(backend);
        (window, field, text_input)
    }

    fn send_preedit(client: &TestClient, text_input: &zwp_text_input_v3::ZwpTextInputV3) {
        client.send(
            text_input,
            zwp_text_input_v3::Event::PreeditString {
                text: Some("a".to_owned()),
                cursor_begin: 1,
                cursor_end: 1,
            },
        );
        client.send(text_input, zwp_text_input_v3::Event::Done { serial: 0 });
    }

    #[gpui::test]
    fn the_preedit_goes_away_with_the_input_method(cx: &mut TestAppContext) {
        let client = TestClient::connect();
        let (window, field, text_input) = text_field(&client, cx);
        send_preedit(&client, &text_input);
        assert_eq!(field.0.borrow().text, "a");

        client.send(
            &text_input,
            zwp_text_input_v3::Event::Leave {
                surface: window.0.surface(),
            },
        );

        assert_eq!(field.0.borrow().text, "");
        assert_eq!(field.0.borrow().marked, None);
    }

    #[gpui::test]
    fn a_composed_letter_is_typed_even_if_it_is_bound_to_a_key(cx: &mut TestAppContext) {
        let client = TestClient::connect();
        let (window, field, text_input) = text_field(&client, cx);
        // A binding takes every key.
        window.on_input(Box::new(|_| gpui::DispatchEventResult::default()));

        send_preedit(&client, &text_input);
        assert_eq!(field.0.borrow().marked, Some(0..1));
        client.send(
            &text_input,
            zwp_text_input_v3::Event::CommitString {
                text: Some("a".to_owned()),
            },
        );
        client.send(&text_input, zwp_text_input_v3::Event::Done { serial: 0 });

        assert_eq!(field.0.borrow().text, "a");
        assert_eq!(field.0.borrow().marked, None);
    }

    #[derive(Default)]
    struct FakeImeCursorRectangleSink {
        cursor_rectangles: RefCell<Vec<(i32, i32, i32, i32)>>,
        commit_count: Cell<usize>,
    }

    impl ImeCursorRectangleSink for FakeImeCursorRectangleSink {
        fn set_ime_cursor_rectangle(&self, x: i32, y: i32, width: i32, height: i32) {
            self.cursor_rectangles
                .borrow_mut()
                .push((x, y, width, height));
        }

        fn commit_ime_state(&self) {
            self.commit_count.set(self.commit_count.get() + 1);
        }
    }

    #[test]
    fn a_button_pressed_before_a_dialog_opened_is_released() {
        let client = TestClient::connect();
        let window = client.open_window();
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
            window
                .0
                .handle_input(PlatformInput::MouseDown(gpui::MouseDownEvent {
                    button,
                    ..Default::default()
                }));
        };
        let release = |button| {
            window
                .0
                .handle_input(PlatformInput::MouseUp(gpui::MouseUpEvent {
                    button,
                    ..Default::default()
                }));
        };

        press(MouseButton::Left);
        window.0.add_child(window.0.surface().id(), true);
        // The window got neither this press nor its release.
        press(MouseButton::Right);
        release(MouseButton::Right);
        release(MouseButton::Left);
        release(MouseButton::Left);
        assert_eq!(
            *buttons.borrow(),
            [(MouseButton::Left, true), (MouseButton::Left, false)]
        );
    }

    #[test]
    fn a_file_drag_ends_in_a_window_that_a_dialog_blocks() {
        let client = TestClient::connect();
        let window = client.open_window();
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
        let send = |event| window.0.handle_input(PlatformInput::FileDrop(event));
        let position = Point::default();
        window.0.add_child(window.0.surface().id(), true);

        send(FileDropEvent::Pending { position });
        assert!(events.borrow().is_empty());
        for event in [
            FileDropEvent::Submit { position },
            FileDropEvent::Exited,
            FileDropEvent::Ended,
        ] {
            send(event);
        }
        assert!(
            matches!(
                events.borrow().as_slice(),
                [
                    FileDropEvent::Exited,
                    FileDropEvent::Exited,
                    FileDropEvent::Ended
                ]
            ),
            "{events:?}"
        );
    }

    #[test]
    fn a_drag_that_ends_late_leaves_the_next_one_alone() {
        const DATA_DEVICE_MANAGER: RegistryEvent =
            RegistryEvent::Global(6, "wl_data_device_manager", 3);

        let mut client = TestClient::connect_with(&[DATA_DEVICE_MANAGER], &[]);
        let window = client.open_window();
        let ended = Rc::new(Cell::new(0));
        window.on_input(Box::new({
            let ended = ended.clone();
            move |input| {
                if let PlatformInput::FileDrop(FileDropEvent::Ended) = input {
                    ended.set(ended.get() + 1);
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let start_drag = |client: &TestClient, path: &str| {
            let paths = FileDragPaths::new([(PathBuf::from(path), false)]);
            let started = WaylandClientStatePtr(Rc::downgrade(&client.wayland.0))
                .start_external_drag(&window.0.surface(), &ExternalDragPayload::Files(paths));
            assert!(started);
            let state = client.state();
            let source = state.external_drag.as_ref().expect("a drag").source.clone();
            let kind = source.data::<DataSourceKind>().expect("a kind").clone();
            (source, kind)
        };

        // The target of the first drop is still busy when the next drag begins.
        let (first, first_kind) = start_drag(&client, "/tmp/first");
        let (second, second_kind) = start_drag(&client, "/tmp/second");

        let (writer, mut reader) = UnixStream::pair().expect("socket pair");
        client.send_with_data(
            &first,
            wl_data_source::Event::Send {
                mime_type: FILE_LIST_MIME_TYPE.to_owned(),
                fd: writer.into(),
            },
            &first_kind,
        );
        client.dispatch();
        let mut sent = String::new();
        reader.read_to_string(&mut sent).expect("the URI list");
        assert_eq!(sent, "file:///tmp/first\r\n");

        client.send_with_data(&first, wl_data_source::Event::DndFinished, &first_kind);
        assert_eq!(ended.get(), 0);
        assert!(
            client
                .state()
                .external_drag
                .as_ref()
                .is_some_and(|drag| drag.source == second)
        );

        client.send_with_data(&second, wl_data_source::Event::DndFinished, &second_kind);
        assert_eq!(ended.get(), 1);
        assert!(client.state().external_drag.is_none());
    }

    #[test]
    fn a_drag_ends_when_the_button_was_released_before_it_began() {
        use wl_pointer::ButtonState::{Pressed, Released};
        const BTN_LEFT: u32 = 0x110;
        const DATA_DEVICE_MANAGER: RegistryEvent =
            RegistryEvent::Global(6, "wl_data_device_manager", 3);

        let client = TestClient::connect_with(&[DATA_DEVICE_MANAGER], &[]);
        let window = client.open_window();
        let events = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let events = events.clone();
            move |input| {
                match input {
                    PlatformInput::MouseUp(_) => events.borrow_mut().push("released"),
                    PlatformInput::FileDrop(FileDropEvent::Ended) => {
                        events.borrow_mut().push("ended")
                    }
                    _ => {}
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        let enter = || {
            client.send(
                &pointer,
                wl_pointer::Event::Enter {
                    serial: 1,
                    surface: window.0.surface(),
                    surface_x: 30.0,
                    surface_y: 40.0,
                },
            )
        };
        let button = |state| {
            client.send(
                &pointer,
                wl_pointer::Event::Button {
                    serial: 2,
                    time: 0,
                    button: BTN_LEFT,
                    state: WEnum::Value(state),
                },
            )
        };
        let start_drag = || {
            let paths = FileDragPaths::new([(PathBuf::from("/tmp/file"), false)]);
            let started = WaylandClientStatePtr(Rc::downgrade(&client.wayland.0))
                .start_external_drag(&window.0.surface(), &ExternalDragPayload::Files(paths));
            assert!(started);
            client
                .state()
                .external_drag
                .as_ref()
                .expect("a drag")
                .source
                .clone()
        };

        enter();
        button(Pressed);
        let refused = start_drag();
        button(Released);
        assert_eq!(*events.borrow(), ["released", "ended"]);
        assert!(client.state().external_drag.is_none());
        assert!(!refused.is_alive());

        // The compositor takes the pointer for this one. Its target is still busy with the drop
        // when the next click comes.
        events.borrow_mut().clear();
        button(Pressed);
        let accepted = start_drag();
        client.send(
            &pointer,
            wl_pointer::Event::Leave {
                serial: 3,
                surface: window.0.surface(),
            },
        );
        enter();
        button(Pressed);
        button(Released);
        assert_eq!(*events.borrow(), ["released"]);
        assert!(client.state().external_drag.is_some());
        assert!(accepted.is_alive());
    }

    #[test]
    fn leaving_cancels_held_buttons_before_mouse_exited() {
        use wl_pointer::ButtonState::{Pressed, Released};
        const BTN_LEFT: u32 = 0x110;
        const BTN_RIGHT: u32 = 0x111;
        const CONTROL: u32 = 1 << 2;

        let client = TestClient::connect();
        let keyboard = client.enable_keyboard();
        let keymap = TEST_KEYMAP.as_bytes();
        client.send(
            &keyboard,
            wl_keyboard::Event::Keymap {
                format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1),
                fd: keymap_file(keymap),
                size: keymap.len() as u32,
            },
        );
        let window = client.open_window();
        let dialog = client.open_window();
        let events = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let events = events.clone();
            move |input| {
                match input {
                    PlatformInput::MouseUp(event) => events.borrow_mut().push((
                        "up",
                        Some(event.button),
                        event.position,
                        event.modifiers,
                        event.click_count,
                    )),
                    PlatformInput::MouseExited(event) => events.borrow_mut().push((
                        "exit",
                        event.pressed_button,
                        event.position,
                        event.modifiers,
                        0,
                    )),
                    _ => {}
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        let enter_pointer = |serial| {
            client.send(
                &pointer,
                wl_pointer::Event::Enter {
                    serial,
                    surface: window.0.surface(),
                    surface_x: 30.,
                    surface_y: 40.,
                },
            );
        };
        let button = |serial, code, state| {
            client.send(
                &pointer,
                wl_pointer::Event::Button {
                    serial,
                    time: serial * 1_000,
                    button: code,
                    state: WEnum::Value(state),
                },
            );
        };
        let leave_pointer = |serial| {
            client.send(
                &pointer,
                wl_pointer::Event::Leave {
                    serial,
                    surface: window.0.surface(),
                },
            );
        };

        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                keys: Vec::new(),
            },
        );
        client.send(
            &keyboard,
            wl_keyboard::Event::Modifiers {
                serial: 2,
                mods_depressed: CONTROL,
                mods_latched: 0,
                mods_locked: 0,
                group: 0,
            },
        );

        let inside = point(px(30.), px(40.));
        let cancelled = point(px(-1.), px(-1.));

        // 1. Multiple held buttons cancel off-window in press order before MouseExited.
        enter_pointer(3);
        button(4, BTN_LEFT, Pressed);
        button(5, BTN_RIGHT, Pressed);
        leave_pointer(6);
        assert_eq!(
            events.take(),
            [
                (
                    "up",
                    Some(MouseButton::Left),
                    cancelled,
                    Modifiers::control(),
                    1
                ),
                (
                    "up",
                    Some(MouseButton::Right),
                    cancelled,
                    Modifiers::control(),
                    1
                ),
                ("exit", None, inside, Modifiers::control(), 0),
            ]
        );
        assert!(!window.is_hovered());

        // 2. Without keyboard focus, cancelled releases drop modifiers just like MouseExited.
        client.send(
            &keyboard,
            wl_keyboard::Event::Leave {
                serial: 7,
                surface: window.0.surface(),
            },
        );
        enter_pointer(8);
        button(9, BTN_LEFT, Pressed);
        leave_pointer(10);
        assert_eq!(
            events.take(),
            [
                (
                    "up",
                    Some(MouseButton::Left),
                    cancelled,
                    Modifiers::default(),
                    1
                ),
                ("exit", None, inside, Modifiers::default(), 0),
            ]
        );

        // 3. Normal release leaves no held button to cancel on Leave.
        enter_pointer(11);
        button(12, BTN_LEFT, Pressed);
        button(13, BTN_LEFT, Released);
        leave_pointer(14);
        assert_eq!(
            events.take(),
            [
                (
                    "up",
                    Some(MouseButton::Left),
                    inside,
                    Modifiers::default(),
                    1
                ),
                ("exit", None, inside, Modifiers::default(), 0),
            ]
        );

        // 4. A press started before a modal dialog blocked the window still cancels on Leave,
        // while a press ignored while blocked does not produce a stray MouseUp.
        enter_pointer(15);
        button(16, BTN_LEFT, Pressed);
        window.0.add_child(dialog.0.surface().id(), true);
        button(17, BTN_RIGHT, Pressed);
        leave_pointer(18);
        assert_eq!(
            events.take(),
            [
                (
                    "up",
                    Some(MouseButton::Left),
                    cancelled,
                    Modifiers::default(),
                    1
                ),
                ("exit", None, inside, Modifiers::default(), 0),
            ]
        );
    }

    #[test]
    fn losing_pointer_capability_cancels_held_buttons() {
        use wl_pointer::ButtonState::Pressed;
        const BTN_LEFT: u32 = 0x110;

        let client = TestClient::connect();
        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Pointer),
            },
        );
        let pointer = client.state().wl_pointer.clone().expect("pointer");
        let window = client.open_window();
        let events = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let events = events.clone();
            move |input| {
                match input {
                    PlatformInput::MouseUp(event) => {
                        events
                            .borrow_mut()
                            .push(("up", Some(event.button), event.position));
                    }
                    PlatformInput::MouseExited(event) => {
                        events
                            .borrow_mut()
                            .push(("exit", event.pressed_button, event.position));
                    }
                    _ => {}
                }
                gpui::DispatchEventResult::default()
            }
        }));

        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: window.0.surface(),
                surface_x: 15.,
                surface_y: 25.,
            },
        );
        client.send(
            &pointer,
            wl_pointer::Event::Button {
                serial: 2,
                time: 20,
                button: BTN_LEFT,
                state: WEnum::Value(Pressed),
            },
        );
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::empty()),
            },
        );

        assert_eq!(
            events.take(),
            [
                ("up", Some(MouseButton::Left), point(px(-1.), px(-1.))),
                ("exit", None, point(px(15.), px(25.))),
            ]
        );
        assert!(!window.is_hovered());
    }

    #[test]
    fn external_drag_leave_keeps_left_button_while_cancelling_others() {
        use wl_pointer::ButtonState::Pressed;
        const BTN_LEFT: u32 = 0x110;
        const BTN_RIGHT: u32 = 0x111;
        const DATA_DEVICE_MANAGER: RegistryEvent =
            RegistryEvent::Global(6, "wl_data_device_manager", 3);

        let client = TestClient::connect_with(&[DATA_DEVICE_MANAGER], &[]);
        let window = client.open_window();
        let events = Rc::new(RefCell::new(Vec::new()));
        window.on_input(Box::new({
            let events = events.clone();
            move |input| {
                match input {
                    PlatformInput::MouseUp(event) => {
                        events
                            .borrow_mut()
                            .push(("up", Some(event.button), event.position));
                    }
                    PlatformInput::MouseExited(event) => {
                        events
                            .borrow_mut()
                            .push(("exit", event.pressed_button, event.position));
                    }
                    _ => {}
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        let enter = |serial| {
            client.send(
                &pointer,
                wl_pointer::Event::Enter {
                    serial,
                    surface: window.0.surface(),
                    surface_x: 10.,
                    surface_y: 20.,
                },
            );
        };
        let press = |serial, code| {
            client.send(
                &pointer,
                wl_pointer::Event::Button {
                    serial,
                    time: serial * 10,
                    button: code,
                    state: WEnum::Value(Pressed),
                },
            );
        };
        let leave = |serial| {
            client.send(
                &pointer,
                wl_pointer::Event::Leave {
                    serial,
                    surface: window.0.surface(),
                },
            );
        };

        enter(1);
        press(2, BTN_LEFT);
        press(3, BTN_RIGHT);
        let paths = FileDragPaths::new([(PathBuf::from("/tmp/file"), false)]);
        assert!(
            WaylandClientStatePtr(Rc::downgrade(&client.wayland.0))
                .start_external_drag(&window.0.surface(), &ExternalDragPayload::Files(paths))
        );
        leave(4);
        assert_eq!(
            events.take(),
            [
                ("up", Some(MouseButton::Right), point(px(-1.), px(-1.))),
                ("exit", Some(MouseButton::Left), point(px(10.), px(20.))),
            ]
        );

        // Once the drag already took the pointer, a later press on the same window still cancels
        // on Leave even if the previous drag target has not finished yet.
        enter(5);
        press(6, BTN_LEFT);
        leave(7);
        assert_eq!(
            events.take(),
            [
                ("up", Some(MouseButton::Left), point(px(-1.), px(-1.))),
                ("exit", None, point(px(10.), px(20.))),
            ]
        );
    }

    #[test]
    fn a_drag_keeps_only_the_press_of_its_own_window() {
        let client = TestClient::connect_with(
            &[RegistryEvent::Global(6, "wl_data_device_manager", 3)],
            &[],
        );
        let source = client.open_window();
        let other = client.open_window();
        let released = Rc::new(Cell::new(0));
        other.on_input(Box::new({
            let released = released.clone();
            move |input| {
                if let PlatformInput::MouseUp(_) = input {
                    released.set(released.get() + 1);
                }
                gpui::DispatchEventResult::default()
            }
        }));
        let paths = FileDragPaths::new([(PathBuf::from("/tmp/file"), false)]);
        assert!(
            WaylandClientStatePtr(Rc::downgrade(&client.wayland.0))
                .start_external_drag(&source.0.surface(), &ExternalDragPayload::Files(paths))
        );
        let pointer = wl_pointer::WlPointer::inert(client.connection().backend().downgrade());
        let surface = other.0.surface();
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 1,
                surface: surface.clone(),
                surface_x: 10.,
                surface_y: 20.,
            },
        );
        // Two devices of one seat can press the same button.
        for serial in [2, 3] {
            client.send(
                &pointer,
                wl_pointer::Event::Button {
                    serial,
                    time: serial,
                    button: 0x110,
                    state: WEnum::Value(wl_pointer::ButtonState::Pressed),
                },
            );
        }
        client.send(&pointer, wl_pointer::Event::Leave { serial: 4, surface });
        assert_eq!(released.get(), 1);
    }

    #[test]
    fn builds_terminated_uri_list_for_each_dragged_path() {
        let paths = FileDragPaths::new([
            (PathBuf::from("/tmp/first"), false),
            (PathBuf::from("/tmp/nested directory"), true),
        ]);

        assert_eq!(
            file_uri_list(&paths),
            "file:///tmp/first\r\nfile:///tmp/nested%20directory\r\n"
        );
    }

    #[test]
    fn builds_empty_uri_list_without_paths() {
        assert!(file_uri_list(&FileDragPaths::default()).is_empty());
    }

    fn ime_cursor_bounds(x: f32) -> Bounds<Pixels> {
        Bounds::new(point(px(x), px(20.25)), size(px(1.0), px(18.75)))
    }

    #[test]
    fn caches_cursor_rectangle_committed_after_done() {
        let text_input = FakeImeCursorRectangleSink::default();
        let mut last_ime_cursor_rectangle = None;
        let initial_bounds = ime_cursor_bounds(10.0);
        let updated_bounds = ime_cursor_bounds(20.0);

        update_ime_cursor_rectangle(&text_input, &mut last_ime_cursor_rectangle, initial_bounds);
        set_ime_cursor_rectangle_after_done(
            &text_input,
            &mut last_ime_cursor_rectangle,
            updated_bounds,
            true,
        );
        update_ime_cursor_rectangle(&text_input, &mut last_ime_cursor_rectangle, updated_bounds);

        assert_eq!(text_input.commit_count.get(), 2);
        assert_eq!(text_input.cursor_rectangles.borrow().len(), 2);
    }

    #[test]
    fn skips_unchanged_cursor_rectangle_after_done() {
        let text_input = FakeImeCursorRectangleSink::default();
        let mut last_ime_cursor_rectangle = None;
        let bounds = ime_cursor_bounds(10.0);

        update_ime_cursor_rectangle(&text_input, &mut last_ime_cursor_rectangle, bounds);
        set_ime_cursor_rectangle_after_done(
            &text_input,
            &mut last_ime_cursor_rectangle,
            bounds,
            true,
        );

        assert_eq!(text_input.commit_count.get(), 1);
        assert_eq!(text_input.cursor_rectangles.borrow().len(), 1);
    }

    #[test]
    fn skips_cursor_rectangles_with_unchanged_protocol_coordinates() {
        let text_input = FakeImeCursorRectangleSink::default();
        let mut last_ime_cursor_rectangle = None;

        update_ime_cursor_rectangle(
            &text_input,
            &mut last_ime_cursor_rectangle,
            ime_cursor_bounds(10.25),
        );
        update_ime_cursor_rectangle(
            &text_input,
            &mut last_ime_cursor_rectangle,
            ime_cursor_bounds(10.75),
        );

        assert_eq!(text_input.commit_count.get(), 1);
        assert_eq!(
            text_input.cursor_rectangles.borrow().as_slice(),
            &[(10, 20, 1, 19)]
        );
    }

    const TEST_KEYMAP: &str = "xkb_keymap {
    xkb_keycodes \"gpui\" { <AC01> = 38; <AB05> = 56; };
    xkb_types \"gpui\" { };
    xkb_compat \"gpui\" { };
    xkb_symbols \"gpui\" {
        key <AC01> { [ a ], repeat = yes };
        key <AB05> { [ b ], repeat = no };
    };
};";

    const TWO_LAYOUT_KEYMAP: &str = "xkb_keymap {
    xkb_keycodes \"gpui\" { <AE06> = 15; <AC01> = 38; };
    xkb_types \"gpui\" {
        type \"TWO_LEVEL\" { modifiers = Shift; map[Shift] = Level2; };
    };
    xkb_compat \"gpui\" { };
    xkb_symbols \"gpui\" {
        name[Group1] = \"English\";
        name[Group2] = \"Russian\";
        key <AE06> {
            type = \"TWO_LEVEL\",
            symbols[Group1] = [ 6, asciicircum ],
            symbols[Group2] = [ 6, asciicircum ]
        };
        key <AC01> {
            type = \"TWO_LEVEL\",
            symbols[Group1] = [ a, A ],
            symbols[Group2] = [ Cyrillic_ef, Cyrillic_EF ]
        };
    };
};";

    fn keymap_file(contents: &[u8]) -> OwnedFd {
        let path = std::env::temp_dir().join(format!(
            "gpui-wayland-keymap-{}-{}",
            std::process::id(),
            contents.len()
        ));
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("create keymap file");
        std::fs::remove_file(&path).expect("remove keymap file");
        file.write_all(contents).expect("write keymap file");
        OwnedFd::from(file)
    }

    #[test]
    fn restoring_hidden_cursor_defaults_to_arrow_when_style_was_never_set() {
        const SHAPE: RegistryEvent = RegistryEvent::Global(6, "wp_cursor_shape_manager_v1", 1);

        let client = TestClient::connect_with(&[SHAPE], &[]);
        let window = client.open_window();
        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(
                    wl_seat::Capability::Pointer | wl_seat::Capability::Keyboard,
                ),
            },
        );
        let pointer = client.state().wl_pointer.clone().expect("pointer");
        let keyboard = client.state().wl_keyboard.clone().expect("keyboard");
        let shape_device_id = client
            .state()
            .cursor_shape_device
            .as_ref()
            .expect("cursor shape device")
            .id()
            .protocol_id();

        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 7,
                surface: window.0.surface(),
                surface_x: 10.0,
                surface_y: 20.0,
            },
        );
        assert_eq!(client.state().cursor_style, None);
        assert!(client.wayland.is_cursor_visible());
        assert_eq!(
            client.last_request(
                shape_device_id,
                wp_cursor_shape_device_v1::REQ_SET_SHAPE_OPCODE
            ),
            None
        );

        client.wayland.hide_cursor_until_mouse_moves();
        assert!(!client.wayland.is_cursor_visible());
        assert_eq!(
            client.last_request(
                pointer.id().protocol_id(),
                wl_pointer::REQ_SET_CURSOR_OPCODE
            ),
            Some(vec![7, 0, 0, 0])
        );

        client.send(
            &pointer,
            wl_pointer::Event::Motion {
                time: 1,
                surface_x: 12.0,
                surface_y: 20.0,
            },
        );
        assert!(client.wayland.is_cursor_visible());
        assert_eq!(
            client.last_request(
                shape_device_id,
                wp_cursor_shape_device_v1::REQ_SET_SHAPE_OPCODE
            ),
            Some(vec![7, wp_cursor_shape_device_v1::Shape::Default as u32])
        );

        client.send(
            &keyboard,
            wl_keyboard::Event::Enter {
                serial: 8,
                surface: window.0.surface(),
                keys: Vec::new(),
            },
        );
        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 9,
                surface: window.0.surface(),
                surface_x: 12.0,
                surface_y: 20.0,
            },
        );
        client.wayland.hide_cursor_until_mouse_moves();
        assert!(!client.wayland.is_cursor_visible());

        client.send(
            &keyboard,
            wl_keyboard::Event::Leave {
                serial: 10,
                surface: window.0.surface(),
            },
        );
        assert!(client.wayland.is_cursor_visible());
        assert_eq!(
            client.last_request(
                shape_device_id,
                wp_cursor_shape_device_v1::REQ_SET_SHAPE_OPCODE
            ),
            Some(vec![9, wp_cursor_shape_device_v1::Shape::Default as u32])
        );
    }

    #[test]
    fn restoring_hidden_cursor_uses_style_set_while_hidden() {
        const SHAPE: RegistryEvent = RegistryEvent::Global(6, "wp_cursor_shape_manager_v1", 1);

        let client = TestClient::connect_with(&[SHAPE], &[]);
        let window = client.open_window();
        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Pointer),
            },
        );
        let pointer = client.state().wl_pointer.clone().expect("pointer");
        let shape_device_id = client
            .state()
            .cursor_shape_device
            .as_ref()
            .expect("cursor shape device")
            .id()
            .protocol_id();

        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 7,
                surface: window.0.surface(),
                surface_x: 10.0,
                surface_y: 20.0,
            },
        );
        client.wayland.hide_cursor_until_mouse_moves();
        client.wayland.set_cursor_style(CursorStyle::IBeam);
        assert!(!client.wayland.is_cursor_visible());
        assert_eq!(
            client.last_request(
                shape_device_id,
                wp_cursor_shape_device_v1::REQ_SET_SHAPE_OPCODE
            ),
            None
        );

        client.send(
            &pointer,
            wl_pointer::Event::Motion {
                time: 1,
                surface_x: 14.0,
                surface_y: 20.0,
            },
        );
        assert!(client.wayland.is_cursor_visible());
        assert_eq!(
            client.last_request(
                shape_device_id,
                wp_cursor_shape_device_v1::REQ_SET_SHAPE_OPCODE
            ),
            Some(vec![7, wp_cursor_shape_device_v1::Shape::Text as u32])
        );
    }

    #[test]
    fn restoring_hidden_cursor_skips_shape_request_without_mouse_focus() {
        const SHAPE: RegistryEvent = RegistryEvent::Global(6, "wp_cursor_shape_manager_v1", 1);

        let client = TestClient::connect_with(&[SHAPE], &[]);
        let window = client.open_window();
        let seat = client.state().wl_seat.clone();
        client.send(
            &seat,
            wl_seat::Event::Capabilities {
                capabilities: WEnum::Value(wl_seat::Capability::Pointer),
            },
        );
        let pointer = client.state().wl_pointer.clone().expect("pointer");
        let shape_device_id = client
            .state()
            .cursor_shape_device
            .as_ref()
            .expect("cursor shape device")
            .id()
            .protocol_id();

        client.send(
            &pointer,
            wl_pointer::Event::Enter {
                serial: 7,
                surface: window.0.surface(),
                surface_x: 10.0,
                surface_y: 20.0,
            },
        );
        client.wayland.hide_cursor_until_mouse_moves();
        client.wayland.set_cursor_style(CursorStyle::IBeam);
        assert_eq!(
            client.last_request(
                shape_device_id,
                wp_cursor_shape_device_v1::REQ_SET_SHAPE_OPCODE
            ),
            None
        );

        client.wayland.0.borrow_mut().mouse_focused_window = None;
        client.wayland.0.borrow_mut().restore_cursor_after_hide();

        assert!(client.wayland.is_cursor_visible());
        assert_eq!(
            client.last_request(
                shape_device_id,
                wp_cursor_shape_device_v1::REQ_SET_SHAPE_OPCODE
            ),
            None
        );
    }
}
