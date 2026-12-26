use std::{
    cell::{Cell, Ref, RefCell, RefMut},
    ffi::c_void,
    mem,
    ptr::NonNull,
    rc::Rc,
    time::{Duration, Instant},
};

use calloop::ping::Ping;
use gpui_util::collections::FxHashMap;

use raw_window_handle as rwh;
use wayland_backend::client::ObjectId;
use wayland_client::WEnum;
use wayland_client::{
    Proxy,
    protocol::{wl_callback, wl_output, wl_seat, wl_surface},
};
use wayland_protocols::ext::background_effect::v1::client::ext_background_effect_surface_v1;
use wayland_protocols::wp::text_input::zv3::client::zwp_text_input_v3::ContentHint;
use wayland_protocols::wp::viewporter::client::wp_viewport;
use wayland_protocols::xdg::decoration::zv1::client::zxdg_toplevel_decoration_v1;
use wayland_protocols::xdg::shell::client::xdg_popup;
use wayland_protocols::xdg::shell::client::xdg_positioner;
use wayland_protocols::xdg::shell::client::xdg_surface;
use wayland_protocols::xdg::shell::client::xdg_toplevel::{self};
use wayland_protocols::{
    wp::fractional_scale::v1::client::wp_fractional_scale_v1,
    xdg::dialog::v1::client::xdg_dialog_v1::XdgDialogV1,
};
use wayland_protocols_plasma::blur::client::org_kde_kwin_blur;
use wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_surface_v1;

use super::cpu_surface::WaylandCpuSurface;
use crate::linux::wayland::{display::WaylandDisplay, serial::SerialKind};
use crate::linux::{
    Globals, ImeInput, Output, PendingActivation, Renderer, RendererContext, TitlebarDoubleClick,
    WaylandClientStatePtr, get_window,
    window::{WindowEvents, WindowState},
};
use gpui::{
    AnyWindowHandle, Bounds, Capslock, Corners, Decorations, DevicePixels, ExternalDragPayload,
    FocusId, FrameRequestSource, InputRegion, Modifiers, Pixels, PlatformDisplay,
    PlatformFrameSignal, PlatformInput, PlatformInputHandler, PlatformWindow, Point,
    RequestFrameOptions, ResizeEdge, Scene, Size, Task, Tiling, WindowAppearance,
    WindowBackgroundAppearance, WindowBounds, WindowControls, WindowDecorations, WindowKind,
    WindowParams, WindowVisibility,
    layer_shell::{Anchor, LayerShellNotSupportedError},
    point,
    popup::PopupOptions,
    px, size,
};
use gpui_renderer_wgpu::{CompositorGpuHint, WgpuSurfaceConfig, wgpu};

/// The longest string in a request, in bytes. A longer message than 4096 bytes ends the connection,
/// and with it the app. The string shares it with a header and the other arguments.
const STRING_LIMIT: usize = 4000;

/// Prepares text for a request. `wayland-client` panics on a string with a NUL byte.
fn wayland_string(text: &str) -> String {
    text[..text.floor_char_boundary(STRING_LIMIT)].replace('\0', " ")
}

#[derive(Debug, Clone, Copy)]
struct RawWindow {
    window: *mut c_void,
    display: *mut c_void,
}

// Safety: The raw pointers in RawWindow point to Wayland surface/display
// which are valid for the window's lifetime. These are used only for
// passing to wgpu which needs Send+Sync for surface creation.
unsafe impl Send for RawWindow {}
unsafe impl Sync for RawWindow {}

impl rwh::HasWindowHandle for RawWindow {
    fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let window = NonNull::new(self.window).unwrap();
        let handle = rwh::WaylandWindowHandle::new(window);
        Ok(unsafe { rwh::WindowHandle::borrow_raw(handle.into()) })
    }
}
impl rwh::HasDisplayHandle for RawWindow {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        let display = NonNull::new(self.display).unwrap();
        let handle = rwh::WaylandDisplayHandle::new(display);
        Ok(unsafe { rwh::DisplayHandle::borrow_raw(handle.into()) })
    }
}

#[derive(Debug)]
struct InProgressConfigure {
    /// The compositor leaves a zero dimension of a windowed toplevel to the window.
    size: Option<Size<Pixels>>,
    fullscreen: bool,
    maximized: bool,
    resizing: bool,
    visibility: WindowVisibility,
    tiling: Tiling,
}

fn clamp_wayland_min_size(size: Size<Pixels>) -> (i32, i32) {
    let clamp = |value: Pixels| {
        let value = f32::from(value);
        if value.is_finite() && value > 0.0 {
            value as i32
        } else {
            0
        }
    };
    (clamp(size.width), clamp(size.height))
}

/// What an input method or an on-screen keyboard may do with the text of a field.
fn content_hint(configuration: &gpui::TextInputConfiguration) -> ContentHint {
    let mut hint = match configuration.autocapitalize {
        gpui::Autocapitalize::None => ContentHint::None,
        gpui::Autocapitalize::Words => ContentHint::Titlecase,
        gpui::Autocapitalize::Sentences => ContentHint::AutoCapitalization,
        gpui::Autocapitalize::Characters => ContentHint::Uppercase,
    };
    if configuration.suggestions {
        hint |= ContentHint::Completion | ContentHint::Spellcheck;
    }
    if configuration.autocorrect {
        hint |= ContentHint::Spellcheck;
    }
    hint
}

pub(super) struct WaylandWindowState {
    surface_state: WaylandSurfaceState,
    parent: Option<WaylandWindowStatePtr>,
    /// Child surfaces mapped to whether they block this window's input (dialogs
    /// block, popups don't). Children are closed before this window closes.
    children: FxHashMap<ObjectId, bool>,
    pub(super) surface: wl_surface::WlSurface,
    title: String,
    app_id: Option<String>,
    appearance: WindowAppearance,
    kde_blur: Option<org_kde_kwin_blur::OrgKdeKwinBlur>,
    background_effects: Option<ext_background_effect_surface_v1::ExtBackgroundEffectSurfaceV1>,
    viewport: Option<wp_viewport::WpViewport>,
    /// The part of the buffer that the viewport shows, unless it shows all of it.
    crop: Option<Size<DevicePixels>>,
    fractional_scale: Option<wp_fractional_scale_v1::WpFractionalScaleV1>,
    outputs: FxHashMap<ObjectId, Option<Output>>,
    display: Option<(ObjectId, Output)>,
    globals: Globals,
    /// The renderer is taken when the window is dropped. Its GPU objects use the Wayland
    /// connection, so they mustn't outlive the window, which a display mode switch relies on.
    common: WindowState<WaylandCpuSurface>,
    /// Whether the renderer draws text for subpixels in the order blue, green, red.
    is_bgr: bool,
    /// Whether the panel has the horizontal subpixels that text is drawn for. An output that says
    /// it has none, or has them in columns, shows colored fringes around subpixel text.
    has_horizontal_subpixels: bool,
    /// Whether the user can drag the window by its own titlebar.
    is_movable: bool,
    is_resizable: bool,
    is_minimizable: bool,
    /// What an input method may do with the text of the focused field.
    content_hint: ContentHint,
    bounds: Bounds<Pixels>,
    pending_client_resize: Option<Size<Pixels>>,
    /// Sizes that the app gave the window and the compositor hasn't answered, oldest first.
    unanswered_resizes: Vec<Size<Pixels>>,
    scale: f32,
    /// The scale of the next buffer. The surface gets it together with that buffer.
    buffer_scale: Option<i32>,
    ime_focus: Option<FocusId>,
    decorations: WindowDecorations,
    fullscreen: bool,
    maximized: bool,
    tiling: Tiling,
    /// The last bounds the window had while neither tiled, maximized nor fullscreen.
    window_bounds: Bounds<Pixels>,
    /// Whether the compositor ever left the window untiled. Some report each window as tiled, and
    /// then `window_bounds` follows the tiled size.
    was_untiled: bool,
    client: WaylandClientStatePtr,
    handle: AnyWindowHandle,
    presentation: PresentationState,
    pending_frame_callback: Option<wl_callback::WlCallback>,
    in_progress_configure: Option<InProgressConfigure>,
    deferred_configure: Option<(u32, InProgressConfigure)>,
    resize_throttle: bool,
    /// Waits until the size stays the same for a while, which ends a resize.
    resize_pause: Option<Task<()>>,
    in_progress_window_controls: Option<WindowControls>,
    window_controls: WindowControls,
    client_inset: Option<Pixels>,
    client_corner_radii: Corners<Pixels>,
}

const MAX_UNANSWERED_RESIZES: usize = 16;

const FRACTIONAL_SCALE_DENOMINATOR: f32 = 120.0;

fn toplevel_scale(numerator: u32) -> f32 {
    let scale = numerator as f32 / FRACTIONAL_SCALE_DENOMINATOR;
    // A scale rounded down moves an edge at half a pixel to the left, both when
    // allocating the buffer and when drawing the right edge of the window.
    if f64::from(scale) * f64::from(FRACTIONAL_SCALE_DENOMINATOR) < f64::from(numerator) {
        scale.next_up()
    } else {
        scale
    }
}

/// How long a window has to keep its size until its buffers get that size again.
const RESIZE_PAUSE: Duration = Duration::from_millis(300);

fn set_crop(
    viewport: Option<&wp_viewport::WpViewport>,
    current: &mut Option<Size<DevicePixels>>,
    crop: Option<Size<DevicePixels>>,
) {
    if let Some(viewport) = viewport
        && *current != crop
    {
        // The protocol unsets the part with -1 for all four values.
        let (x, y, width, height) = crop.map_or((-1., -1., -1., -1.), |crop| {
            (0., 0., crop.width.0.into(), crop.height.0.into())
        });
        viewport.set_source(x, y, width, height);
        *current = crop;
    }
}

fn toplevel_viewport_size(size: Size<Pixels>) -> Size<Pixels> {
    // set_destination and xdg_surface take whole coordinates. The layout and the
    // buffer have to start from the same size that the compositor gets.
    size.map(|length| length.floor().max(px(1.0)))
}

pub(super) enum WaylandSurfaceState {
    Xdg(WaylandXdgSurfaceState),
    LayerShell(WaylandLayerSurfaceState),
    Popup(WaylandPopupSurfaceState),
}

impl WaylandSurfaceState {
    fn new(
        surface: &wl_surface::WlSurface,
        globals: &Globals,
        params: &WindowParams,
        parent: Option<WaylandWindowStatePtr>,
        popup_grab: Option<(u32, wl_seat::WlSeat)>,
        target_output: Option<wl_output::WlOutput>,
    ) -> anyhow::Result<Self> {
        // For layer_shell windows, create a layer surface instead of an xdg surface
        if let WindowKind::LayerShell(options) = &params.kind {
            let Some(layer_shell) = globals.layer_shell.as_ref() else {
                return Err(LayerShellNotSupportedError.into());
            };

            let layer_surface = layer_shell.get_layer_surface(
                &surface,
                target_output.as_ref(),
                super::layer_shell::wayland_layer(options.layer),
                wayland_string(&options.namespace),
                &globals.qh,
                surface.id(),
            );

            layer_surface.set_anchor(super::layer_shell::wayland_anchor(options.anchor));
            layer_surface.set_keyboard_interactivity(
                super::layer_shell::wayland_keyboard_interactivity(
                    options.keyboard_interactivity,
                    layer_surface.version(),
                ),
            );

            if let Some(margin) = options.margin {
                layer_surface.set_margin(
                    f32::from(margin.0) as i32,
                    f32::from(margin.1) as i32,
                    f32::from(margin.2) as i32,
                    f32::from(margin.3) as i32,
                )
            }

            if let Some(exclusive_zone) = options.exclusive_zone {
                layer_surface.set_exclusive_zone(f32::from(exclusive_zone) as i32);
            }

            if let Some(exclusive_edge) = options.exclusive_edge {
                Self::apply_exclusive_edge(&layer_surface, options.anchor, exclusive_edge);
            }

            return Ok(WaylandSurfaceState::LayerShell(
                WaylandLayerSurfaceState::new(
                    layer_surface,
                    options.anchor,
                    params.window_bounds.get_bounds().size,
                ),
            ));
        }

        if let WindowKind::AnchoredPopup(options) = &params.kind {
            let Some(parent) = parent.as_ref() else {
                return Err(anyhow::anyhow!("popup parent window not found"));
            };

            let size = whole_surface_size(params.window_bounds.get_bounds().size);
            let positioner =
                build_popup_positioner(globals, options, size, parent.window_geometry());

            let xdg_surface = globals
                .wm_base
                .get_xdg_surface(&surface, &globals.qh, surface.id());

            // A layer-shell parent takes a null xdg parent and is attached via the layer
            // surface. Every other surface kind has an xdg_surface to parent to directly.
            let xdg_popup = if let Some(parent_layer_surface) = parent.layer_surface() {
                let xdg_popup = xdg_surface.get_popup(None, &positioner, &globals.qh, surface.id());
                parent_layer_surface.get_popup(&xdg_popup);
                xdg_popup
            } else {
                xdg_surface.get_popup(
                    parent.xdg_surface().as_ref(),
                    &positioner,
                    &globals.qh,
                    surface.id(),
                )
            };
            positioner.destroy();

            let has_grab = popup_grab.is_some();
            if let Some((serial, seat)) = popup_grab {
                xdg_popup.grab(&seat, serial);
            }

            // Non-blocking: the parent keeps its input so it can dismiss the popup on
            // clicks in its own window.
            parent.add_child(surface.id(), false);

            return Ok(WaylandSurfaceState::Popup(WaylandPopupSurfaceState {
                xdg_surface,
                xdg_popup,
                has_grab,
                options: options.clone(),
                requested_size: Cell::new(size),
                next_reposition_token: Cell::new(0),
                is_repositioning: Cell::new(false),
            }));
        }

        // All other WindowKinds result in a regular xdg surface
        let xdg_surface = globals
            .wm_base
            .get_xdg_surface(&surface, &globals.qh, surface.id());

        let toplevel = xdg_surface.get_toplevel(&globals.qh, surface.id());

        // Compositors match the window to its application as soon as the toplevel
        // exists, so the app ID must be set before the slow renderer creation.
        if let Some(title) = params
            .titlebar
            .as_ref()
            .and_then(|titlebar| titlebar.title.as_ref())
        {
            toplevel.set_title(wayland_string(title));
        }
        if let Some(app_id) = params.app_id.as_ref() {
            toplevel.set_app_id(wayland_string(app_id));
        }

        let xdg_parent = parent.as_ref().and_then(|w| w.toplevel());

        if params.kind == WindowKind::Floating || params.kind == WindowKind::Dialog {
            toplevel.set_parent(xdg_parent.as_ref());
        }

        let dialog = if params.kind == WindowKind::Dialog {
            globals.dialog.as_ref().map(|dialog| {
                let xdg_dialog = dialog.get_xdg_dialog(&toplevel, &globals.qh, ());
                xdg_dialog.set_modal();
                xdg_dialog
            })
        } else {
            None
        };

        let mut min_size = Size::default();
        if let Some(size) = params.window_min_size {
            let (width, height) = clamp_wayland_min_size(size);
            toplevel.set_min_size(width, height);
            min_size = gpui::size(px(width as f32), px(height as f32));
        }

        // Attempt to set up window decorations based on the requested configuration
        let decoration = globals
            .decoration_manager
            .as_ref()
            .map(|decoration_manager| {
                decoration_manager.get_toplevel_decoration(&toplevel, &globals.qh, surface.id())
            });

        Ok(WaylandSurfaceState::Xdg(WaylandXdgSurfaceState {
            xdg_surface,
            toplevel,
            decoration,
            dialog,
            target_output,
            min_size,
            configure_bounds: None,
        }))
    }
}

pub(super) struct WaylandXdgSurfaceState {
    xdg_surface: xdg_surface::XdgSurface,
    toplevel: xdg_toplevel::XdgToplevel,
    decoration: Option<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1>,
    dialog: Option<XdgDialogV1>,
    /// The output of the display that the window was opened for.
    target_output: Option<wl_output::WlOutput>,
    min_size: Size<Pixels>,
    /// The largest window geometry that the compositor has space for, if it told one. It is for
    /// example the size of the monitor without its panels.
    configure_bounds: Option<Size<Pixels>>,
}

impl WaylandXdgSurfaceState {
    /// Asks for fullscreen on the display that the window is on. The compositor knows it, unless
    /// `display` is still unknown because the window is just opening.
    fn set_fullscreen(&self, display: Option<&ObjectId>) {
        let output = self
            .target_output
            .as_ref()
            .filter(|output| display.is_none() && output.is_alive());
        self.toplevel.set_fullscreen(output);
    }
}

pub(super) struct WaylandLayerSurfaceState {
    layer_surface: zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
    anchor: Anchor,
    /// Last `set_size` request in protocol units. A zero axis is left to the compositor.
    requested_size: Size<u32>,
}

impl WaylandLayerSurfaceState {
    fn new(
        layer_surface: zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
        anchor: Anchor,
        size: Size<Pixels>,
    ) -> Self {
        let mut layer = Self {
            layer_surface,
            anchor,
            requested_size: Size::default(),
        };
        layer.request_size(size);
        layer
    }

    fn request_size(&mut self, size: Size<Pixels>) {
        let mut size = size.map(|dimension| f32::from(dimension) as u32);
        if size.width == 0 && !self.anchor.contains(Anchor::LEFT | Anchor::RIGHT) {
            size.width = 1;
        }
        if size.height == 0 && !self.anchor.contains(Anchor::TOP | Anchor::BOTTOM) {
            size.height = 1;
        }
        self.requested_size = size;
        self.layer_surface.set_size(size.width, size.height);
    }

    fn configured_size(&self, width: u32, height: u32, current: Size<Pixels>) -> Size<Pixels> {
        fn resolve_axis(requested: u32, suggested: u32, current: Pixels) -> Pixels {
            match (requested, suggested) {
                (0, 0) => current,
                (0, suggested) => px(suggested as f32),
                (requested, _) => px(requested as f32),
            }
        }

        size(
            resolve_axis(self.requested_size.width, width, current.width),
            resolve_axis(self.requested_size.height, height, current.height),
        )
    }
}

pub(super) struct WaylandPopupSurfaceState {
    xdg_surface: xdg_surface::XdgSurface,
    xdg_popup: xdg_popup::XdgPopup,
    // `options` can ask for a grab, but before the first press there is none to get.
    has_grab: bool,
    // Kept so the popup can be re-anchored via `xdg_popup.reposition` when resized.
    options: PopupOptions,
    // The size of the last positioner, which leaves out the popup's shadow.
    requested_size: Cell<Size<Pixels>>,
    next_reposition_token: Cell<u32>,
    // Whether the compositor still has to answer a reposition.
    is_repositioning: Cell<bool>,
}

fn popup_anchor_rect(
    anchor_rect: Bounds<Pixels>,
    parent_geometry: Bounds<Pixels>,
) -> (i32, i32, i32, i32) {
    // The protocol wants the anchor rect relative to the parent's window geometry, while
    // `anchor_rect` is in gpui window coordinates (surface-local). A rect extending
    // outside the geometry or with a zero size is a protocol error, so translate, then clamp
    // to at least one pixel inside the geometry, pulling the origin inward at the edges.
    let anchor_rect = Bounds {
        origin: anchor_rect.origin - parent_geometry.origin,
        size: anchor_rect.size,
    };
    let one = Point::new(px(1.0), px(1.0));
    // The geometry is sent to the compositor truncated.
    let geometry_bottom_right: Point<Pixels> = parent_geometry.size.map(|side| side.floor()).into();
    let top_left = anchor_rect
        .origin
        .min(&(geometry_bottom_right - one))
        .max(&Point::default());
    let bottom_right = anchor_rect
        .bottom_right()
        .min(&geometry_bottom_right)
        .max(&(top_left + one));
    // The protocol takes whole numbers. Round each edge, not the size, so that the
    // far edges stay on the anchor.
    let edge = |value: Pixels| value.as_f32().round() as i32;
    let (left, top) = (edge(top_left.x), edge(top_left.y));
    (
        left,
        top,
        edge(bottom_right.x) - left,
        edge(bottom_right.y) - top,
    )
}

fn build_popup_positioner(
    globals: &Globals,
    options: &PopupOptions,
    size: Size<Pixels>,
    parent_geometry: Bounds<Pixels>,
) -> xdg_positioner::XdgPositioner {
    let positioner = globals.wm_base.create_positioner(&globals.qh, ());
    // A zero or negative size is a protocol error.
    positioner.set_size(
        f32::from(size.width).max(1.0) as i32,
        f32::from(size.height).max(1.0) as i32,
    );

    let (x, y, width, height) = popup_anchor_rect(options.anchor_rect, parent_geometry);
    positioner.set_anchor_rect(x, y, width, height);

    positioner.set_anchor(super::popup::wayland_anchor(options.anchor));
    positioner.set_gravity(super::popup::wayland_gravity(options.gravity));
    positioner.set_constraint_adjustment(super::popup::wayland_constraint_adjustment(
        options.constraint_adjustment,
    ));
    positioner.set_offset(
        f32::from(options.offset.x) as i32,
        f32::from(options.offset.y) as i32,
    );
    positioner
}

impl WaylandSurfaceState {
    fn ack_configure(&self, serial: u32) {
        match self {
            WaylandSurfaceState::Xdg(WaylandXdgSurfaceState { xdg_surface, .. }) => {
                xdg_surface.ack_configure(serial);
                #[cfg(test)]
                super::decoration_test_support::record_ack(xdg_surface, serial);
            }
            WaylandSurfaceState::LayerShell(WaylandLayerSurfaceState { layer_surface, .. }) => {
                layer_surface.ack_configure(serial);
            }
            WaylandSurfaceState::Popup(WaylandPopupSurfaceState { xdg_surface, .. }) => {
                xdg_surface.ack_configure(serial);
            }
        }
    }

    fn decoration(&self) -> Option<&zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1> {
        if let WaylandSurfaceState::Xdg(WaylandXdgSurfaceState { decoration, .. }) = self {
            decoration.as_ref()
        } else {
            None
        }
    }

    fn toplevel(&self) -> Option<&xdg_toplevel::XdgToplevel> {
        if let WaylandSurfaceState::Xdg(WaylandXdgSurfaceState { toplevel, .. }) = self {
            Some(toplevel)
        } else {
            None
        }
    }

    fn xdg_surface(&self) -> Option<&xdg_surface::XdgSurface> {
        match self {
            WaylandSurfaceState::Xdg(WaylandXdgSurfaceState { xdg_surface, .. }) => {
                Some(xdg_surface)
            }
            WaylandSurfaceState::Popup(WaylandPopupSurfaceState { xdg_surface, .. }) => {
                Some(xdg_surface)
            }
            WaylandSurfaceState::LayerShell(_) => None,
        }
    }

    fn layer_surface(&self) -> Option<&zwlr_layer_surface_v1::ZwlrLayerSurfaceV1> {
        if let WaylandSurfaceState::LayerShell(WaylandLayerSurfaceState { layer_surface, .. }) =
            self
        {
            Some(layer_surface)
        } else {
            None
        }
    }

    fn set_geometry(&self, x: i32, y: i32, width: i32, height: i32) {
        match self {
            WaylandSurfaceState::Xdg(WaylandXdgSurfaceState { xdg_surface, .. }) => {
                xdg_surface.set_window_geometry(x, y, width, height);
            }
            // The layer-shell requested size is independent of the configured drawable size.
            WaylandSurfaceState::LayerShell(_) => {}
            WaylandSurfaceState::Popup(WaylandPopupSurfaceState { xdg_surface, .. }) => {
                xdg_surface.set_window_geometry(x, y, width, height);
            }
        }
    }

    // Re-anchors a mapped popup at a new size via `xdg_popup.reposition`. Repositioning an
    // unmapped popup (before the first configure) is a protocol error.
    fn reposition_popup(
        &self,
        globals: &Globals,
        size: Size<Pixels>,
        parent_geometry: Bounds<Pixels>,
    ) {
        if let WaylandSurfaceState::Popup(WaylandPopupSurfaceState {
            xdg_popup,
            options,
            requested_size,
            next_reposition_token,
            is_repositioning,
            ..
        }) = self
            && xdg_popup.version() >= xdg_popup::REQ_REPOSITION_SINCE
        {
            requested_size.set(size);
            let token = next_reposition_token.get();
            next_reposition_token.set(token.wrapping_add(1));
            is_repositioning.set(true);

            let positioner = build_popup_positioner(globals, options, size, parent_geometry);
            xdg_popup.reposition(&positioner, token);
            positioner.destroy();
        }
    }

    fn set_exclusive_zone(&self, zone: i32) -> bool {
        if let WaylandSurfaceState::LayerShell(WaylandLayerSurfaceState { layer_surface, .. }) =
            self
        {
            layer_surface.set_exclusive_zone(zone);
            true
        } else {
            false
        }
    }

    /// An exclusive edge must be a single edge that the surface is anchored to,
    /// otherwise the compositor raises a fatal `invalid_exclusive_edge` protocol
    /// error. An invalid edge is logged and ignored, as is any edge on a layer shell
    /// too old to take one. Returns whether it applied.
    fn apply_exclusive_edge(
        layer_surface: &zwlr_layer_surface_v1::ZwlrLayerSurfaceV1,
        anchor: Anchor,
        edge: Anchor,
    ) -> bool {
        if layer_surface.version() < zwlr_layer_surface_v1::REQ_SET_EXCLUSIVE_EDGE_SINCE {
            log::warn!("ignoring exclusive edge {edge:?}: the compositor's layer shell is too old");
            false
        } else if edge.bits().count_ones() == 1 && anchor.contains(edge) {
            layer_surface.set_exclusive_edge(super::layer_shell::wayland_anchor(edge));
            true
        } else {
            log::warn!(
                "ignoring exclusive edge {edge:?}: must be a single edge of the surface anchor {anchor:?}"
            );
            false
        }
    }

    fn set_exclusive_edge(&self, edge: Anchor) -> bool {
        if let WaylandSurfaceState::LayerShell(WaylandLayerSurfaceState {
            layer_surface,
            anchor,
            ..
        }) = self
        {
            Self::apply_exclusive_edge(layer_surface, *anchor, edge)
        } else {
            false
        }
    }

    fn destroy(&mut self) {
        match self {
            WaylandSurfaceState::Xdg(WaylandXdgSurfaceState {
                xdg_surface,
                toplevel,
                decoration: _decoration,
                dialog,
                ..
            }) => {
                // drop the dialog before toplevel so compositor can explicitly unapply it's effects
                if let Some(dialog) = dialog {
                    dialog.destroy();
                }

                // The role object (toplevel) must always be destroyed before the xdg_surface.
                // See https://wayland.app/protocols/xdg-shell#xdg_surface:request:destroy
                toplevel.destroy();
                xdg_surface.destroy();
            }
            WaylandSurfaceState::LayerShell(WaylandLayerSurfaceState { layer_surface, .. }) => {
                layer_surface.destroy();
            }
            WaylandSurfaceState::Popup(WaylandPopupSurfaceState {
                xdg_surface,
                xdg_popup,
                ..
            }) => {
                // Role object before its xdg_surface, as with the toplevel above.
                xdg_popup.destroy();
                xdg_surface.destroy();
            }
        }
    }
}

#[derive(Clone)]
pub(crate) struct WaylandWindowStatePtr {
    state: Rc<RefCell<WaylandWindowState>>,
    events: Rc<WindowEvents>,
    frame_loop: Rc<Cell<FrameLoop>>,
    frame_ping: Ping,
}

impl WaylandWindowState {
    fn has_toplevel_viewport(&self) -> bool {
        self.viewport.is_some() && self.surface_state.toplevel().is_some()
    }

    /// Asks the compositor to say when to draw the next frame, without showing a new one.
    fn request_frame_callback(&mut self) {
        if self.pending_frame_callback.is_none() {
            let callback = self.surface.frame(&self.globals.qh, self.surface.id());
            self.pending_frame_callback = Some(callback);
        }
        self.surface.commit();
    }

    pub(crate) fn new(
        handle: AnyWindowHandle,
        surface: wl_surface::WlSurface,
        surface_state: WaylandSurfaceState,
        appearance: WindowAppearance,
        viewport: Option<wp_viewport::WpViewport>,
        fractional_scale: Option<wp_fractional_scale_v1::WpFractionalScaleV1>,
        client: WaylandClientStatePtr,
        globals: Globals,
        renderer_context: RendererContext,
        compositor_gpu: Option<CompositorGpuHint>,
        options: WindowParams,
        parent: Option<WaylandWindowStatePtr>,
    ) -> anyhow::Result<Self> {
        let mut bounds = options.window_bounds.get_bounds();
        bounds.size = whole_surface_size(bounds.size);
        if matches!(&surface_state, WaylandSurfaceState::LayerShell(_)) {
            // Zero is a protocol request for layer-shell, but not a valid drawable dimension.
            bounds.size = bounds
                .size
                .map(|dimension| px(f32::from(dimension).max(1.0)));
        }
        let renderer = {
            let raw_window = RawWindow {
                window: surface.id().as_ptr().cast::<c_void>(),
                display: surface
                    .backend()
                    .upgrade()
                    .unwrap()
                    .display_ptr()
                    .cast::<c_void>(),
            };
            let config = WgpuSurfaceConfig {
                size: Size {
                    width: DevicePixels(f32::from(bounds.size.width) as i32),
                    height: DevicePixels(f32::from(bounds.size.height) as i32),
                },
                transparent: true,
                // Prefer Mailbox to avoid blocking. Falls back to FIFO if Mailbox is unsupported.
                preferred_present_mode: Some(wgpu::PresentMode::Mailbox),
            };
            Renderer::new(
                &renderer_context,
                &raw_window,
                config,
                compositor_gpu,
                || Ok(WaylandCpuSurface::new(surface.clone(), globals.clone())),
            )?
        };

        if let WaylandSurfaceState::Xdg(ref xdg_state) = surface_state {
            // Set max window size based on the GPU's maximum texture dimension.
            // This prevents the window from being resized larger than what the GPU can render.
            let max_texture_size = renderer.max_texture_size() as i32;
            xdg_state
                .toplevel
                .set_max_size(max_texture_size, max_texture_size);
        }

        if !options.is_resizable {
            let mut fixed_sizes = globals.fixed_sizes.borrow_mut();
            fixed_sizes.insert(surface.id(), bounds.size);
        }

        let title = surface_state
            .toplevel()
            .and(options.titlebar)
            .and_then(|titlebar| titlebar.title)
            .unwrap_or_default();
        Ok(Self {
            surface_state,
            parent,
            children: FxHashMap::default(),
            surface,
            title: title.to_string(),
            app_id: options.app_id,
            kde_blur: None,
            background_effects: None,
            viewport,
            crop: None,
            fractional_scale,
            globals,
            outputs: FxHashMap::default(),
            display: None,
            common: WindowState::new(Some(renderer), WindowVisibility::Visible),
            is_bgr: false,
            has_horizontal_subpixels: true,
            is_movable: options.is_movable,
            is_resizable: options.is_resizable,
            is_minimizable: options.is_minimizable,
            content_hint: ContentHint::None,
            bounds,
            pending_client_resize: None,
            unanswered_resizes: Vec::new(),
            scale: 1.0,
            buffer_scale: None,
            ime_focus: None,
            decorations: WindowDecorations::Client,
            fullscreen: false,
            maximized: false,
            tiling: Tiling::default(),
            window_bounds: bounds,
            was_untiled: false,
            in_progress_configure: None,
            deferred_configure: None,
            resize_throttle: false,
            resize_pause: None,
            client,
            appearance,
            handle,
            presentation: PresentationState::Unpresented,
            pending_frame_callback: None,
            in_progress_window_controls: None,
            window_controls: WindowControls::default(),
            client_inset: None,
            client_corner_radii: Corners::default(),
        })
    }

    pub(super) fn is_transparent(&self) -> bool {
        self.decorations == WindowDecorations::Client
            || self.common.background_appearance != WindowBackgroundAppearance::Opaque
    }

    /// Follows the subpixels of the window's output. Returns whether their order changed.
    fn update_subpixel_layout(&mut self) -> bool {
        use wayland_client::protocol::wl_output::Subpixel;
        let subpixel = self
            .display
            .as_ref()
            .and_then(|(_, output)| output.subpixel);
        let is_bgr = subpixel == Some(Subpixel::HorizontalBgr);
        let has_horizontal_subpixels = !matches!(
            subpixel,
            Some(Subpixel::None | Subpixel::VerticalRgb | Subpixel::VerticalBgr)
        );
        let had_horizontal_subpixels =
            mem::replace(&mut self.has_horizontal_subpixels, has_horizontal_subpixels);
        if mem::replace(&mut self.is_bgr, is_bgr) == is_bgr {
            return had_horizontal_subpixels != has_horizontal_subpixels;
        }
        if let Some(renderer) = &mut self.common.renderer {
            renderer.set_subpixel_layout(is_bgr);
        }
        true
    }

    fn primary_output_scale(&mut self) -> Option<i32> {
        let mut ready = self
            .outputs
            .iter()
            .filter_map(|(id, output)| output.as_ref().map(|output| (id, output)))
            .peekable();
        let has_ready_output = ready.peek().is_some();
        // Пока новых данных нет, окно помнит последний дисплей.
        let mut current_output = self.display.take().filter(|(id, _)| {
            !has_ready_output || self.outputs.get(id).is_some_and(Option::is_some)
        });
        let mut scale = 1;
        for (id, output) in ready {
            if let Some((_, output_data)) = &current_output {
                if output.scale > output_data.scale {
                    current_output = Some((id.clone(), output.clone()));
                }
            } else {
                current_output = Some((id.clone(), output.clone()));
            }
            scale = scale.max(output.scale);
        }
        self.display = current_output;
        (has_ready_output || self.outputs.is_empty()).then_some(scale)
    }

    /// Tells the compositor which part of a surface of `size` is the window. The rest is the
    /// shadow around it.
    fn set_window_geometry(&self, size: Size<Pixels>) {
        let window_geometry = inset_by_tiling(
            Bounds {
                origin: Point::default(),
                size,
            },
            self.inset(),
            self.tiling,
        )
        .map(|v| f32::from(v) as i32)
        .map_size(|v| if v <= 0 { 1 } else { v });

        self.surface_state.set_geometry(
            window_geometry.origin.x,
            window_geometry.origin.y,
            window_geometry.size.width,
            window_geometry.size.height,
        );
    }

    /// Whether a configure with this size answers a resize by the app that a newer one replaced.
    /// Sway answers each of them, and the window would get the older size back.
    fn answers_older_resize(&mut self, size: Size<Pixels>) -> bool {
        match self
            .unanswered_resizes
            .iter()
            .position(|resize| *resize == size)
        {
            Some(index) => {
                self.unanswered_resizes.drain(..=index);
            }
            // The compositor chose another size.
            None => self.unanswered_resizes.clear(),
        }
        !self.unanswered_resizes.is_empty()
    }

    /// Repositions a popup that was resized or got a shadow since the last positioner. Returns
    /// whether the compositor still has to answer, which one that can't reposition never has.
    fn reposition_changed_popup(&self) -> bool {
        let WaylandSurfaceState::Popup(popup) = &self.surface_state else {
            return false;
        };
        // The compositor places the popup without its shadow.
        let bounds = Bounds::new(Point::default(), self.window_bounds.size);
        let size = inset_by_tiling(bounds, self.inset(), self.tiling).size;
        if popup.requested_size.get() != size {
            let parent_geometry = self
                .parent
                .as_ref()
                .map(|parent| parent.window_geometry())
                .unwrap_or_default();
            self.surface_state
                .reposition_popup(&self.globals, size, parent_geometry);
        }
        popup.is_repositioning.get()
    }

    fn is_maximized_or_fullscreen(&self) -> bool {
        match &self.in_progress_configure {
            Some(configure) => configure.maximized || configure.fullscreen,
            None => self.maximized || self.fullscreen,
        }
    }

    /// Resizes a window that the user can't resize to `size`.
    fn fix_size(&self, size: Size<Pixels>) {
        if !self.is_maximized_or_fullscreen()
            && let Some(fixed) = self
                .globals
                .fixed_sizes
                .borrow_mut()
                .get_mut(&self.surface.id())
        {
            *fixed = size;
        }
        self.limit_size();
    }

    /// Tells the compositor the minimum size of the window, or to keep the size of one that the
    /// user can't resize, while it is neither maximized nor fullscreen.
    fn limit_size(&self) {
        if self.is_maximized_or_fullscreen() {
            return;
        }
        let Some(toplevel) = self.surface_state.toplevel() else {
            return;
        };
        // The limits, like the window geometry, leave out the shadow around the window.
        let limit = |size| {
            Bounds::new(Point::default(), size)
                .inset(self.inset())
                .size
                .map(|value| (f32::from(value) as i32).max(1))
        };
        let fixed_sizes = self.globals.fixed_sizes.borrow();
        if let Some(size) = fixed_sizes.get(&self.surface.id()).copied().map(limit) {
            toplevel.set_min_size(size.width, size.height);
            toplevel.set_max_size(size.width, size.height);
        } else if let WaylandSurfaceState::Xdg(xdg) = &self.surface_state {
            let size = if xdg.min_size == Size::default() {
                Size::default()
            } else {
                limit(xdg.min_size)
            };
            toplevel.set_min_size(size.width, size.height);
        }
    }

    /// The geometry of a new window that is smaller than its minimum or larger than the space that
    /// the compositor has for it.
    fn limited_opening_geometry(&self) -> Option<Size<Pixels>> {
        let WaylandSurfaceState::Xdg(xdg) = &self.surface_state else {
            return None;
        };
        let fixed_sizes = self.globals.fixed_sizes.borrow();
        if fixed_sizes.contains_key(&self.surface.id()) {
            return None;
        }
        // The minimum, unlike the geometry, includes the shadow around the window.
        let geometry = |size| {
            let bounds = Bounds::new(Point::default(), size);
            inset_by_tiling(bounds, self.inset(), self.tiling).size
        };
        let min_size = geometry(xdg.min_size);
        let geometry = geometry(self.bounds.size);
        let limited = xdg
            .configure_bounds
            .map_or(geometry, |bounds| geometry.min(&bounds))
            .max(&min_size);
        (limited != geometry).then_some(limited)
    }

    /// Lifts the limits, because compositors may refuse fullscreen to a window with a fixed size.
    fn lift_size_limits(&self) {
        let fixed_sizes = self.globals.fixed_sizes.borrow();
        if fixed_sizes.contains_key(&self.surface.id())
            && let Some(toplevel) = self.surface_state.toplevel()
        {
            toplevel.set_min_size(0, 0);
            toplevel.set_max_size(0, 0);
            self.surface.commit();
        }
    }

    pub(super) fn inset(&self) -> Pixels {
        match self.decorations {
            WindowDecorations::Server => px(0.0),
            WindowDecorations::Client => {
                let inset = self.client_inset.unwrap_or(px(0.0));
                if self.has_toplevel_viewport() {
                    // Use the same whole inset for adding and removing the frame.
                    inset.round()
                } else {
                    inset
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PresentationState {
    Unpresented,
    Presented,
    RetryBeforeFirstPresent,
    RetryAfterPresent,
}

impl PresentationState {
    fn requires_presentation(self) -> bool {
        matches!(
            self,
            Self::RetryBeforeFirstPresent | Self::RetryAfterPresent
        )
    }

    fn failed(self) -> Self {
        match self {
            Self::Unpresented | Self::RetryBeforeFirstPresent => Self::RetryBeforeFirstPresent,
            Self::Presented | Self::RetryAfterPresent => Self::RetryAfterPresent,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameLoop {
    Unconfigured,
    /// Not configured yet, and opened with `show: false`.
    UnconfiguredHidden,
    /// Configured, but without a buffer until the window is activated.
    Hidden,
    Ticking,
    RescheduleRequested,
    PresentationFailed,
    AwaitingCallback,
    Scheduled,
    RetryScheduled,
    Parked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SurfaceScaleSource {
    Fractional,
    PreferredBuffer,
    Output,
}

impl SurfaceScaleSource {
    fn for_surface(version: u32, fractional_scale_available: bool) -> Self {
        if fractional_scale_available {
            Self::Fractional
        } else if version >= wl_surface::EVT_PREFERRED_BUFFER_SCALE_SINCE {
            Self::PreferredBuffer
        } else {
            Self::Output
        }
    }
}

pub(crate) struct WaylandWindow(pub(super) WaylandWindowStatePtr);

/// The protocol allows at most 4000 bytes.
const SURROUNDING_TEXT_LIMIT: usize = 4000;

impl Drop for WaylandWindow {
    fn drop(&mut self) {
        self.0.frame_loop.set(FrameLoop::Parked);
        self.0.destroy_child_popups();

        let mut state = self.0.state.borrow_mut();
        let surface_id = state.surface.id();

        if let Some(parent) = state.parent.as_ref() {
            parent.state.borrow_mut().children.remove(&surface_id);
        }

        let client = state.client.clone();
        // Several menus can close at once, in any order.
        let below = std::iter::successors(state.parent.clone(), |window| {
            window.state.borrow().parent.clone()
        })
        .map(|window| window.surface())
        .find(|surface| surface.is_alive());
        if let Some(below) = below {
            client.move_press(&state.surface, below);
        }

        state.common.drop_renderer();
        // A window that was opened from this one keeps the state alive.
        state.common.a11y.clear();

        // Destroy blur first, this has no dependencies.
        if let Some(blur) = &state.kde_blur {
            blur.release();
        }

        // Destroy background effects, this has no dependencies.
        if let Some(background_effects) = &state.background_effects {
            background_effects.destroy();
        }

        // Decorations must be destroyed before the xdg state.
        // See https://wayland.app/protocols/xdg-decoration-unstable-v1#zxdg_toplevel_decoration_v1
        if let Some(decoration) = &state.surface_state.decoration() {
            decoration.destroy();
        }

        // Surface state might contain xdg_toplevel/xdg_surface which can be destroyed now that
        // decorations are gone. layer_surface has no dependencies.
        state.surface_state.destroy();

        if let Some(fractional_scale) = &state.fractional_scale {
            fractional_scale.destroy();
        }

        // Viewport must be destroyed before the wl_surface.
        // See https://wayland.app/protocols/viewporter#wp_viewport
        if let Some(viewport) = &state.viewport {
            viewport.destroy();
        }

        // The wl_surface itself should always be destroyed last.
        state.surface.destroy();

        state.resize_pause = None;
        state.globals.fixed_sizes.borrow_mut().remove(&surface_id);
        client.drop_window(&surface_id);
        let state_ptr = self.0.clone();
        state
            .globals
            .executor
            .spawn(async move {
                state_ptr.close();
            })
            .detach();
        drop(state);
    }
}

impl WaylandWindow {
    fn borrow(&self) -> Ref<'_, WaylandWindowState> {
        self.0.state.borrow()
    }

    fn borrow_mut(&self) -> RefMut<'_, WaylandWindowState> {
        self.0.state.borrow_mut()
    }

    pub(super) fn new(
        handle: AnyWindowHandle,
        globals: Globals,
        renderer_context: RendererContext,
        compositor_gpu: Option<CompositorGpuHint>,
        client: WaylandClientStatePtr,
        params: WindowParams,
        appearance: WindowAppearance,
        parent: Option<WaylandWindowStatePtr>,
        popup_grab: Option<(u32, wl_seat::WlSeat)>,
        target_output: Option<wl_output::WlOutput>,
    ) -> anyhow::Result<(Self, ObjectId)> {
        let surface = globals.compositor.create_surface(&globals.qh, ());
        let surface_state = WaylandSurfaceState::new(
            &surface,
            &globals,
            &params,
            parent.clone(),
            popup_grab,
            target_output,
        )?;

        let fractional_scale = globals
            .fractional_scale_manager()
            .map(|manager| manager.get_fractional_scale(&surface, &globals.qh, surface.id()));

        let viewport = globals
            .viewporter
            .as_ref()
            .map(|viewporter| viewporter.get_viewport(&surface, &globals.qh, ()));

        // A popup belongs to a visible window and is not activated on its own.
        let is_popup = matches!(surface_state, WaylandSurfaceState::Popup(_));
        let starts_hidden = !params.show && !is_popup;
        let frame_loop = if params.show || is_popup {
            FrameLoop::Unconfigured
        } else {
            FrameLoop::UnconfiguredHidden
        };
        let frame_ping = globals.frame_ping.clone();
        let is_dialog = params.kind == WindowKind::Dialog;
        let window_bounds = params.window_bounds;
        let this = Self(WaylandWindowStatePtr {
            state: Rc::new(RefCell::new(WaylandWindowState::new(
                handle,
                surface.clone(),
                surface_state,
                appearance,
                viewport,
                fractional_scale,
                client,
                globals,
                renderer_context,
                compositor_gpu,
                params,
                parent,
            )?)),
            events: Rc::default(),
            frame_loop: Rc::new(Cell::new(frame_loop)),
            frame_ping,
        });

        // The parent ignores input while a dialog is open, so only add one that opened.
        if is_dialog && let Some(parent) = &this.borrow().parent {
            parent.add_child(surface.id(), true);
        }

        // The compositor answers the first commit with the size for the state asked for by then.
        // Asked later, the window would first appear in its windowed size.
        match window_bounds {
            WindowBounds::Maximized(_) => this.zoom(),
            WindowBounds::Fullscreen(_) => this.toggle_fullscreen(),
            WindowBounds::Windowed(_) => {}
        }

        if starts_hidden {
            this.0
                .keep_buffers_while(WindowVisibility::Hidden, &mut this.borrow_mut());
        }

        // Kick things off
        surface.commit();

        Ok((this, surface.id()))
    }
}

impl std::ops::Deref for WaylandWindowStatePtr {
    type Target = WindowEvents;

    fn deref(&self) -> &Self::Target {
        &self.events
    }
}

impl WaylandWindowStatePtr {
    crate::linux::window::window_methods!();

    pub(crate) fn handle(&self) -> AnyWindowHandle {
        self.state.borrow().handle
    }

    pub(super) fn surface_scale(&self) -> f32 {
        self.state.borrow().scale
    }

    pub(crate) fn surface(&self) -> wl_surface::WlSurface {
        self.state.borrow().surface.clone()
    }

    pub(super) fn activate(&self) {
        self.show();
        let state = self.state.borrow();
        if let Some(activation) = &state.globals.activation {
            if let Some(token) = state.client.take_activation_token() {
                activation.activate(token, &state.surface);
                return;
            }
            let token = activation.get_activation_token(
                &state.globals.qh,
                PendingActivation::Window(state.surface.id()),
            );
            if let Some(app_id) = state.app_id.clone() {
                token.set_app_id(wayland_string(&app_id));
            }
            // Without a recent press the compositor won't grant focus, but still request a
            // token: KWin and Mutter mark the window as demanding attention and end their
            // launch feedback once the token is passed to `activate`.
            if let Some(context) = state.client.activation_context() {
                token.set_serial(context.serial.as_raw(), &state.client.seat());
                token.set_surface(&context.requesting_surface);
            } else {
                token.set_surface(&state.surface);
            }
            token.commit();
        }
    }

    pub(crate) fn toplevel(&self) -> Option<xdg_toplevel::XdgToplevel> {
        self.state.borrow().surface_state.toplevel().cloned()
    }

    /// The `xdg_surface` backing this window, if it has one. Used to anchor child popups.
    pub(crate) fn xdg_surface(&self) -> Option<xdg_surface::XdgSurface> {
        self.state.borrow().surface_state.xdg_surface().cloned()
    }

    /// The layer-shell surface backing this window, if it is one. Used to anchor child popups.
    pub(crate) fn layer_surface(&self) -> Option<zwlr_layer_surface_v1::ZwlrLayerSurfaceV1> {
        self.state.borrow().surface_state.layer_surface().cloned()
    }

    /// This window's xdg window geometry in surface-local coordinates. Child popup anchor
    /// rectangles are relative to it, while gpui coordinates are surface-local.
    pub(crate) fn window_geometry(&self) -> Bounds<Pixels> {
        let state = self.state.borrow();
        if state.surface_state.layer_surface().is_some() {
            // A layer surface has no window geometry. Its popups are relative to all of it.
            return state.bounds.map_origin(|_| px(0.0));
        }
        inset_by_tiling(
            state.bounds.map_origin(|_| px(0.0)),
            state.inset(),
            state.tiling,
        )
    }

    #[cfg(test)]
    pub(super) fn has_horizontal_subpixels(&self) -> bool {
        self.state.borrow().has_horizontal_subpixels
    }

    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.state, &other.state)
    }

    /// The window this one is anchored to, if it is a popup.
    pub(crate) fn popup_parent(&self) -> Option<Self> {
        let state = self.state.borrow();
        match state.surface_state {
            WaylandSurfaceState::Popup(_) => state.parent.clone(),
            WaylandSurfaceState::Xdg(_) | WaylandSurfaceState::LayerShell(_) => None,
        }
    }

    /// Destroys the popups anchored to this window, the innermost first. Their windows close
    /// only after this one, but destroying a popup before its child is a protocol error, which
    /// disconnects the application.
    fn destroy_child_popups(&self) {
        let state = self.state.borrow();
        let client = state.client.get_client();
        for child in state.children.keys() {
            let child = get_window(&mut client.borrow_mut(), child);
            if let Some(child) = child.filter(|child| child.popup_parent().is_some()) {
                child.destroy_popup();
            }
        }
    }

    fn destroy_popup(&self) {
        self.destroy_child_popups();
        self.state.borrow_mut().surface_state.destroy();
    }

    /// Takes this popup and those anchored to it off the screen at once, and closes their
    /// windows.
    pub(crate) fn dismiss_popup(&self) {
        self.destroy_popup();
        self.close();
    }

    /// Whether this is a popup that is off the screen already, while its window is still closing.
    pub(crate) fn is_dismissed(&self) -> bool {
        self.xdg_surface()
            .is_some_and(|xdg_surface| !xdg_surface.is_alive())
    }

    /// Whether the window was opened with `show: false` and hasn't been activated since.
    pub(crate) fn is_hidden(&self) -> bool {
        matches!(
            self.frame_loop.get(),
            FrameLoop::UnconfiguredHidden | FrameLoop::Hidden
        )
    }

    /// Acts as if the window had been opened with `show: false`.
    #[cfg(test)]
    pub(crate) fn hide_for_test(&self) {
        self.frame_loop.set(FrameLoop::Hidden);
    }

    pub(crate) fn is_grabbing_popup(&self) -> bool {
        match &self.state.borrow().surface_state {
            WaylandSurfaceState::Popup(popup) => popup.has_grab,
            WaylandSurfaceState::Xdg(_) | WaylandSurfaceState::LayerShell(_) => false,
        }
    }

    pub(crate) fn add_child(&self, child: ObjectId, blocking: bool) {
        let mut state = self.state.borrow_mut();
        state.children.insert(child, blocking);
    }

    pub(crate) fn is_blocked(&self) -> bool {
        let state = self.state.borrow();
        state.children.values().any(|&blocking| blocking)
    }

    pub(crate) fn frame(&self, signal_at: Option<Instant>, signal_source: FrameRequestSource) {
        self.frame_loop.set(FrameLoop::Ticking);
        let deferred_configure = {
            let mut state = self.state.borrow_mut();
            state.resize_throttle = false;
            state.deferred_configure.take()
        };
        if let Some((serial, configure)) = deferred_configure {
            self.apply_configure(serial, Some(configure), true);
        }
        let (force_render, require_presentation) = {
            let state = self.state.borrow();
            // GPUI may throttle this tick without calling draw, so leave the request
            // latched until a draw actually reaches the renderer.
            (
                state.common.redraw_requested,
                state.presentation.requires_presentation(),
            )
        };

        let requested = self.callbacks.request_frame.with(|callback| {
            callback(RequestFrameOptions {
                bypass_inactive_throttling: false,
                force_render,
                require_presentation,
                signal_at,
                signal_source,
            })
        });
        if requested.is_none() {
            self.state.borrow_mut().resize_throttle = false;
            self.frame_loop.set(FrameLoop::Parked);
            return;
        }
        self.update_ime_enabled();

        self.complete_frame();
    }

    fn complete_frame(&self) {
        let mut state = self.state.borrow_mut();

        // A frame that lost the GPU may not have reached the compositor, which then never calls back.
        if state.common.needs_gpu_recovery() {
            self.frame_loop.set(FrameLoop::Parked);
            state.client.schedule_gpu_recovery();
            return;
        }

        let frame_loop = self.frame_loop.get();
        if frame_loop == FrameLoop::AwaitingCallback {
            return;
        }

        if state.presentation.requires_presentation() {
            // Before the first present, or when throttling skipped draw, a
            // callback may never arrive. Otherwise let the compositor pace
            // retries so an occluded window does not keep polling.
            if frame_loop == FrameLoop::PresentationFailed
                && state.presentation == PresentationState::RetryAfterPresent
            {
                state.request_frame_callback();
                self.frame_loop.set(FrameLoop::AwaitingCallback);
                return;
            }

            self.frame_loop.set(FrameLoop::RetryScheduled);
            let surface_id = state.surface.id();
            let client = state.client.clone();
            drop(state);
            client.schedule_frame_retry(&surface_id);
            return;
        }

        if frame_loop == FrameLoop::RescheduleRequested || state.common.redraw_requested {
            // As in `draw_if_changed`, the compositor paces a frame that had nothing to draw, for
            // example while an animation waits for its next step.
            if state.presentation == PresentationState::Presented && !state.common.redraw_requested
            {
                state.request_frame_callback();
                self.frame_loop.set(FrameLoop::AwaitingCallback);
                return;
            }

            self.frame_loop.set(FrameLoop::RetryScheduled);
            let surface_id = state.surface.id();
            let client = state.client.clone();
            drop(state);
            client.schedule_frame_retry(&surface_id);
            return;
        }

        self.frame_loop.set(FrameLoop::Parked);
    }

    pub(crate) fn frame_callback_fired(&self, signal_at: Option<Instant>) {
        // Another wl_surface commit may have carried this callback while a retry
        // timer owned the render-loop wakeup.
        self.state.borrow_mut().pending_frame_callback = None;
        if self.frame_loop.get() == FrameLoop::AwaitingCallback {
            self.frame(signal_at, FrameRequestSource::NativeCallback);
        }
    }

    pub(crate) fn scheduled_frame_fired(&self) {
        if self.frame_loop.get() == FrameLoop::Scheduled {
            // Stamped when the frame turn starts rather than when it was
            // scheduled, as display-driven signals are on other platforms:
            // input dispatched before then isn't the frame's work. The wait
            // from the first invalidation is journaled as the pending frame.
            self.frame(
                PlatformFrameSignal::capture(Instant::now),
                FrameRequestSource::LocalSchedule,
            );
        }
    }

    pub(super) fn wake_gpu_recovery(&self) {
        if !self.needs_gpu_recovery() {
            return;
        }

        if self.frame_loop.get() == FrameLoop::AwaitingCallback {
            self.frame_loop.set(FrameLoop::Parked);
        }
        self.request_redraw();
    }

    pub(crate) fn retry_timer_fired(&self, signal_at: Instant) {
        if self.frame_loop.get() == FrameLoop::RetryScheduled {
            self.frame(
                PlatformFrameSignal::capture(|| signal_at),
                FrameRequestSource::LocalSchedule,
            );
        }
    }

    #[cfg(test)]
    pub(super) fn redraws(&self) -> bool {
        self.state.borrow().common.redraw_requested
    }

    pub(crate) fn is_configured(&self) -> bool {
        !matches!(
            self.frame_loop.get(),
            FrameLoop::Unconfigured | FrameLoop::UnconfiguredHidden
        )
    }

    pub(crate) fn schedule_frame(&self) {
        match self.frame_loop.get() {
            FrameLoop::Parked => {
                self.frame_loop.set(FrameLoop::Scheduled);
                self.frame_ping.ping();
            }
            FrameLoop::Ticking => {
                self.frame_loop.set(FrameLoop::RescheduleRequested);
            }
            // A wake is already armed: a ping or retry timer is in flight, or a
            // presented buffer guarantees a compositor frame callback.
            _ => {}
        }
    }

    /// Runs before each configure is handled.
    pub(super) fn prepare_configure(&self) {
        if self.frame_loop.get() == FrameLoop::UnconfiguredHidden {
            self.frame_loop.set(FrameLoop::Hidden);
        }
        self.state.borrow().limit_size();
    }

    fn keep_buffers_while(&self, visibility: WindowVisibility, state: &mut WaylandWindowState) {
        let window = self.clone();
        let release = async move {
            let mut state = window.state.borrow_mut();
            state.common.release_buffers();
            if let Some(backend) = state.surface.backend().upgrade() {
                let connection = wayland_client::Connection::from_backend(backend);
                connection.flush().ok();
            }
        };
        let buffers = &mut state.common.buffer_release;
        buffers.keep_while(visibility.is_visible(), &state.globals.executor, release);
    }

    /// Draws the first frame of a window that was opened with `show: false`.
    fn show(&self) {
        {
            let mut state = self.state.borrow_mut();
            if state.common.visibility.is_visible() {
                state.common.buffer_release = Default::default();
            }
        }
        match self.frame_loop.get() {
            FrameLoop::UnconfiguredHidden => self.frame_loop.set(FrameLoop::Unconfigured),
            FrameLoop::Hidden => {
                self.frame_loop.set(FrameLoop::Parked);
                self.schedule_frame();
            }
            _ => {}
        }
    }

    pub(super) fn update_ime_enabled(&self) {
        let client = {
            let state = self.state.borrow();
            if !state.common.active {
                return;
            }
            state.client.clone()
        };
        let (ime_enabled, focus) = self
            .callbacks
            .input_handler
            .query(|input_handler| {
                (
                    input_handler.query_accepts_text_input(),
                    input_handler.focus_id(),
                )
            })
            .unwrap_or((false, None));
        let refocused = {
            let mut state = self.state.borrow_mut();
            if !state.common.active {
                return;
            }
            mem::replace(&mut state.ime_focus, focus) != focus
        };
        if Some(ime_enabled) == client.ime_enabled() {
            if ime_enabled {
                if refocused || (client.is_composing() && !self.is_marked()) {
                    client.restart_ime();
                }
                client.update_surrounding_text(self.surrounding_text());
                if let Some(area) = self.get_ime_area() {
                    client.update_ime_position(area);
                }
            }
            return;
        }

        if ime_enabled {
            client.enable_ime();
        } else {
            client.disable_ime();
        }
    }

    fn apply_configure(
        &self,
        serial: u32,
        configure: Option<InProgressConfigure>,
        from_frame: bool,
    ) {
        let mut looks_different = true;
        if let Some(mut configure) = configure {
            let mut state = self.state.borrow_mut();
            let was_maximized = state.maximized;
            let was_fullscreen = state.fullscreen;
            let fullscreen_changed = state.fullscreen != configure.fullscreen;
            let mode_changed = fullscreen_changed || state.maximized != configure.maximized;
            let tiling_changed = state.tiling != configure.tiling;
            state.fullscreen = configure.fullscreen;
            state.maximized = configure.maximized;
            state.tiling = configure.tiling;
            let visibility_changed = state.common.visibility != configure.visibility;
            state.common.visibility = configure.visibility;
            // При интерактивном resize заданный размер ограничивает геометрию.
            if configure.maximized
                || configure.fullscreen
                || (configure.resizing && configure.size.is_some())
            {
                state.pending_client_resize = None;
            }
            if configure.resizing {
                state.resize_throttle = true;
            }
            if !configure.fullscreen && !configure.maximized {
                if state.surface_state.xdg_surface().is_some() {
                    if configure.size.is_none()
                        && matches!(
                            self.frame_loop.get(),
                            FrameLoop::Unconfigured | FrameLoop::Hidden
                        )
                    {
                        configure.size = state.limited_opening_geometry();
                    }
                    let saved = if let WaylandSurfaceState::Xdg(xdg) = &state.surface_state
                        && !state
                            .globals
                            .fixed_sizes
                            .borrow()
                            .contains_key(&state.surface.id())
                    {
                        state.window_bounds.size.max(&xdg.min_size)
                    } else {
                        state.window_bounds.size
                    };
                    // Only xdg sizes describe window geometry excluding client insets.
                    configure.size = configure.windowed_size(
                        state.inset(),
                        was_maximized,
                        was_fullscreen,
                        saved,
                    );
                    if mode_changed || configure.tiling != Tiling::default() || configure.resizing {
                        state.unanswered_resizes.clear();
                    } else if let Some(size) = configure.size
                        && state.answers_older_resize(size)
                    {
                        configure.size = Some(state.bounds.size);
                    }
                }
                let is_untiled = configure.tiling == Tiling::default();
                state.was_untiled |= is_untiled;
                if let Some(size) = configure.size
                    && (is_untiled || !state.was_untiled)
                {
                    state.window_bounds = Bounds {
                        origin: Point::default(),
                        size: state.pending_client_resize.unwrap_or(size),
                    };
                }
            }
            let resized = configure.size.is_some_and(|size| size != state.bounds.size);
            // Layer surfaces and popups draw after each configure.
            looks_different = resized
                || mode_changed
                || tiling_changed
                || visibility_changed
                || configure.resizing
                || !matches!(state.surface_state, WaylandSurfaceState::Xdg(_));
            if visibility_changed {
                self.keep_buffers_while(configure.visibility, &mut state);
            }
            drop(state);
            if visibility_changed {
                self.report_visibility(configure.visibility);
            }
            self.set_resizing(configure.resizing);
            if let Some(size) = configure.size {
                self.resize(size);
            }
            if fullscreen_changed {
                self.notify_resize();
            }
            // Same-size mode changes skip the resize callback, so report them as a move.
            if mode_changed && !resized && !fullscreen_changed {
                self.callbacks.moved.with(|callback| callback());
            }
        }

        let mut state = self.state.borrow_mut();
        state.surface_state.ack_configure(serial);

        state.set_window_geometry(state.bounds.size);

        if from_frame {
            state.common.redraw_requested = true;
            update_window(state);
        } else {
            let initial_configure = self.frame_loop.get() == FrameLoop::Unconfigured;
            // A compositor also configures a window for what it doesn't draw, such as the focus.
            let shown_already = !looks_different
                && !state.common.redraw_requested
                && !state.resize_throttle
                && state.unanswered_resizes.is_empty()
                && !state.presentation.requires_presentation();
            update_window(state);
            if initial_configure {
                self.frame(None, FrameRequestSource::NativeCallback);
            } else if shown_already {
                // The acknowledgement takes effect with the next commit.
                self.state.borrow().surface.commit();
            } else {
                self.request_redraw();
            }
        }
    }

    pub(crate) fn handle_xdg_surface_event(&self, event: xdg_surface::Event) {
        if let xdg_surface::Event::Configure { serial } = event {
            // A popup is drawn once before the first configure, and that draw may resize it or
            // give it a shadow. Wait for the size with these before it appears. KWin also sends
            // the old size when the parent moves meanwhile.
            if !self.is_configured() && self.state.borrow().reposition_changed_popup() {
                return;
            }
            {
                let mut state = self.state.borrow_mut();
                if let Some(window_controls) = state.in_progress_window_controls.take() {
                    state.common.redraw_requested |= state.window_controls != window_controls;
                    state.window_controls = window_controls;

                    drop(state);
                    self.callbacks
                        .appearance_changed
                        .with(|callback| callback());
                }
            }
            let configure = {
                let mut state = self.state.borrow_mut();
                let configure = state.in_progress_configure.take();
                match configure.or_else(|| state.deferred_configure.take().map(|(_, it)| it)) {
                    // Limit interactive resizes to once per vblank
                    Some(configure) if configure.resizing && state.resize_throttle => {
                        state.deferred_configure = Some((serial, configure));
                        return;
                    }
                    configure => {
                        state.deferred_configure = None;
                        configure
                    }
                }
            };
            self.apply_configure(serial, configure, false);
        }
    }

    pub(crate) fn handle_toplevel_decoration_event(
        &self,
        event: zxdg_toplevel_decoration_v1::Event,
    ) {
        if let zxdg_toplevel_decoration_v1::Event::Configure { mode } = event {
            #[cfg(test)]
            if let Some(surface) = self.xdg_surface() {
                super::decoration_test_support::record_decoration(&surface, mode);
            }
            match mode {
                WEnum::Value(zxdg_toplevel_decoration_v1::Mode::ServerSide) => {
                    self.state.borrow_mut().decorations = WindowDecorations::Server;
                    self.callbacks
                        .appearance_changed
                        .with(|callback| callback());
                }
                WEnum::Value(zxdg_toplevel_decoration_v1::Mode::ClientSide) => {
                    self.state.borrow_mut().decorations = WindowDecorations::Client;
                    // Update background to be transparent
                    self.callbacks
                        .appearance_changed
                        .with(|callback| callback());
                }
                WEnum::Value(_) => {
                    log::warn!("Unknown decoration mode");
                    return;
                }
                WEnum::Unknown(v) => {
                    log::warn!("Unknown decoration mode: {}", v);
                    return;
                }
            }
            update_window(self.state.borrow_mut());
            self.request_redraw();
        }
    }

    pub(crate) fn handle_fractional_scale_event(&self, event: wp_fractional_scale_v1::Event) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            let is_toplevel = self.state.borrow().has_toplevel_viewport();
            self.rescale(if is_toplevel {
                toplevel_scale(scale)
            } else {
                scale as f32 / FRACTIONAL_SCALE_DENOMINATOR
            });
            self.request_redraw();
        }
    }

    pub(crate) fn handle_toplevel_event(&self, event: xdg_toplevel::Event) -> bool {
        match event {
            xdg_toplevel::Event::Configure {
                width,
                height,
                states,
            } => {
                self.state.borrow_mut().in_progress_configure =
                    Some(InProgressConfigure::toplevel(width, height, &states));

                false
            }
            // The following xdg_surface.configure applies it.
            xdg_toplevel::Event::ConfigureBounds { width, height } => {
                if let WaylandSurfaceState::Xdg(xdg) = &mut self.state.borrow_mut().surface_state {
                    xdg.configure_bounds = (width > 0 && height > 0)
                        .then(|| size(px(width as f32), px(height as f32)));
                }

                false
            }
            xdg_toplevel::Event::Close => {
                let should_close = self.callbacks.should_close.with(|callback| callback());
                if should_close == Some(true) {
                    self.close();
                }
                should_close.unwrap_or(true)
            }
            xdg_toplevel::Event::WmCapabilities { capabilities } => {
                let mut window_controls = WindowControls {
                    maximize: false,
                    minimize: false,
                    fullscreen: false,
                    window_menu: false,
                };

                let states = extract_states::<xdg_toplevel::WmCapabilities>(&capabilities);

                for state in states {
                    match state {
                        xdg_toplevel::WmCapabilities::Maximize => {
                            window_controls.maximize = true;
                        }
                        xdg_toplevel::WmCapabilities::Minimize => {
                            window_controls.minimize = true;
                        }
                        xdg_toplevel::WmCapabilities::Fullscreen => {
                            window_controls.fullscreen = true;
                        }
                        xdg_toplevel::WmCapabilities::WindowMenu => {
                            window_controls.window_menu = true;
                        }
                        _ => {}
                    }
                }

                let mut state = self.state.borrow_mut();
                state.in_progress_window_controls = Some(window_controls);
                false
            }
            _ => false,
        }
    }

    pub(crate) fn handle_layersurface_event(&self, event: zwlr_layer_surface_v1::Event) -> bool {
        match event {
            zwlr_layer_surface_v1::Event::Configure {
                width,
                height,
                serial,
            } => {
                let mut state = self.state.borrow_mut();
                let WaylandSurfaceState::LayerShell(layer) = &state.surface_state else {
                    return false;
                };
                let size = layer.configured_size(width, height, state.bounds.size);
                state.in_progress_configure = Some(InProgressConfigure {
                    size: Some(size),
                    fullscreen: false,
                    maximized: false,
                    resizing: false,
                    visibility: WindowVisibility::Visible,
                    tiling: Tiling::default(),
                });
                drop(state);

                // just do the same thing we'd do as an xdg_surface
                self.handle_xdg_surface_event(xdg_surface::Event::Configure { serial });

                false
            }
            zwlr_layer_surface_v1::Event::Closed => {
                // unlike xdg, we don't have a choice here: the surface is closing.
                true
            }
            _ => false,
        }
    }

    // Returns `true` if the popup should be closed.
    pub(crate) fn handle_popup_event(&self, event: xdg_popup::Event) -> bool {
        match event {
            // Only the size is needed, the position is the compositor's. The following
            // xdg_surface.configure applies the change.
            xdg_popup::Event::Configure { width, height, .. } => {
                let size = if width <= 0 || height <= 0 {
                    None
                } else {
                    Some(size(px(width as f32), px(height as f32)))
                };

                self.state.borrow_mut().in_progress_configure = Some(InProgressConfigure {
                    size,
                    fullscreen: false,
                    maximized: false,
                    resizing: false,
                    visibility: WindowVisibility::Visible,
                    tiling: Tiling::default(),
                });

                false
            }
            xdg_popup::Event::PopupDone => true,
            // Precedes the reposition's Configure, which does the work. The token is not needed.
            xdg_popup::Event::Repositioned { .. } => {
                if let WaylandSurfaceState::Popup(popup) = &self.state.borrow().surface_state {
                    popup.is_repositioning.set(false);
                }
                false
            }
            _ => false,
        }
    }

    pub(crate) fn handle_surface_event(
        &self,
        event: wl_surface::Event,
        entered_output: Option<Output>,
    ) {
        let mut state = self.state.borrow_mut();
        let scale_source = SurfaceScaleSource::for_surface(
            state.surface.version(),
            state.globals.fractional_scale_manager().is_some(),
        );

        match event {
            wl_surface::Event::Enter { output } => {
                state.outputs.insert(output.id(), entered_output);
            }
            wl_surface::Event::Leave { output } => {
                state.outputs.remove(&output.id());
            }
            wl_surface::Event::PreferredBufferScale { factor } => {
                if scale_source == SurfaceScaleSource::PreferredBuffer {
                    state.buffer_scale = Some(factor);
                    drop(state);
                    self.rescale(factor as f32);
                    self.request_redraw();
                }
                return;
            }
            _ => return,
        }

        drop(state);
        self.outputs_changed(None);
    }

    /// Applies the properties of the outputs that the window is on.
    pub(super) fn outputs_changed(&self, disconnected: Option<&ObjectId>) {
        let mut state = self.state.borrow_mut();
        let previous_display = state.display.as_ref().map(|(id, _)| id.clone());
        if let Some(id) = disconnected {
            let entered = state.outputs.remove(id);
            if previous_display.as_ref() == Some(id) {
                // A surface may have left this output but still remember it as its last display.
                state.display = None;
            } else if entered.is_none() {
                return;
            }
        }
        let scale_source = SurfaceScaleSource::for_surface(
            state.surface.version(),
            state.globals.fractional_scale_manager().is_some(),
        );
        let scale = state.primary_output_scale();
        let display_changed = state.display.as_ref().map(|(id, _)| id) != previous_display.as_ref();
        let subpixels_changed = state.update_subpixel_layout();

        // A minimized window leaves every output, and keeps its scale until it is back on one.
        let new_buffer_scale = scale
            .filter(|_| scale_source == SurfaceScaleSource::Output && !state.outputs.is_empty());
        let scale_changed = new_buffer_scale.is_some_and(|scale| scale as f32 != state.scale);
        if let Some(scale) = new_buffer_scale {
            state.buffer_scale = Some(scale);
        }
        drop(state);
        if let Some(scale) = new_buffer_scale {
            self.rescale(scale as f32);
        }
        if display_changed {
            self.report_display_changed();
        }
        if subpixels_changed || scale_changed {
            self.request_redraw();
        }
    }

    pub(crate) fn handle_ime(&self, ime: ImeInput) {
        self.events.handle_ime(ime, self.is_blocked());
    }

    /// Whether the focused field accepts composition. Password fields do not.
    pub(crate) fn accepts_ime(&self) -> bool {
        self.callbacks
            .input_handler
            .query(PlatformInputHandler::query_accepts_text_input)
            .unwrap_or(false)
    }

    pub(crate) fn surrounding_text(&self) -> Option<(String, usize, usize)> {
        self.callbacks
            .input_handler
            .query(|input_handler| input_handler.surrounding_text(SURROUNDING_TEXT_LIMIT))
            .flatten()
    }

    pub(super) fn content_hint(&self) -> ContentHint {
        self.state.borrow().content_hint
    }

    pub(crate) fn get_ime_area(&self) -> Option<Bounds<Pixels>> {
        self.callbacks
            .input_handler
            .query(PlatformInputHandler::ime_candidate_bounds)
            .flatten()
    }

    pub(crate) fn set_size_and_scale(&self, size: Option<Size<Pixels>>, scale: Option<f32>) {
        let (size, scale) = {
            let mut state = self.state.borrow_mut();
            let size = if state.has_toplevel_viewport() {
                Some(toplevel_viewport_size(size.unwrap_or(state.bounds.size)))
            } else {
                size
            };
            if size.is_none_or(|size| size == state.bounds.size)
                && scale.is_none_or(|scale| scale == state.scale)
            {
                return;
            }
            if let Some(size) = size {
                state.bounds.size = size;
            }
            if let Some(scale) = scale {
                state.scale = scale;
            }
            let device_bounds = state.bounds.to_device_pixels(state.scale);
            if let Some(renderer) = &mut state.common.renderer {
                renderer.update_drawable_size(device_bounds.size);
            }
            (state.bounds.size, state.scale)
        };

        self.callbacks.resize.with(|callback| callback(size, scale));

        let state = self.state.borrow_mut();
        if let Some(viewport) = &state.viewport {
            // A zero or negative size is a protocol error.
            let size = size.map(|length| (f32::from(length) as i32).max(1));
            viewport.set_destination(size.width, size.height);
        }
        update_window(state);
    }

    fn notify_resize(&self) {
        let (size, scale) = {
            let state = self.state.borrow();
            (state.bounds.size, state.scale)
        };
        self.callbacks.resize.with(|callback| callback(size, scale));
    }

    /// Lets the buffers be larger than a window that is being resized. The viewport then shows a
    /// part of them.
    fn set_resizing(&self, is_resizing: bool) {
        let mut state = self.state.borrow_mut();
        // The part is given in buffer pixels, which needs a buffer scale of 1.
        let can_crop = state.viewport.is_some() && state.fractional_scale.is_some();
        let on_processor = state
            .common
            .renderer
            .as_mut()
            .is_some_and(|renderer| renderer.cpu_surface().is_some());
        let is_resizing = is_resizing && can_crop && !on_processor;
        if let Some(renderer) = &mut state.common.renderer {
            renderer.set_resizing(is_resizing);
        }
        // Not every compositor says that a resize ended, so a pause ends it too.
        let pause = is_resizing.then(|| {
            let window = self.clone();
            let executor = &state.globals.executor;
            let pause = executor.background_executor().timer(RESIZE_PAUSE);
            executor.spawn(async move {
                pause.await;
                window.set_resizing(false);
                window.schedule_frame();
            })
        });
        let was_resizing = mem::replace(&mut state.resize_pause, pause).is_some();
        if was_resizing && !is_resizing {
            // The next frame makes buffers of the window's size.
            state.common.redraw_requested = true;
        }
    }

    pub(crate) fn resize(&self, size: Size<Pixels>) {
        self.set_size_and_scale(Some(size), None);
    }

    pub(crate) fn rescale(&self, scale: f32) {
        // Fractional scales are multiples of 1/120. One that was rounded down as a float would
        // draw half a pixel of the window's edge into a buffer that is a pixel too small.
        let exact = (f64::from(scale) * 120.).round() / 120.;
        let scale = if f64::from(scale) < exact {
            scale.next_up()
        } else {
            scale
        };
        self.set_size_and_scale(None, Some(scale));
    }

    pub(crate) fn close(&self) {
        let state = self.state.borrow();
        // Closing is deferred to a task, which can run after the client is dropped by a switch to
        // headless mode. The client's window map, and so any child window, is gone with it.
        let client = state.client.try_get_client();
        let children = state.children.keys().cloned().collect::<Vec<_>>();
        drop(state);

        if let Some(client) = client {
            for child in children {
                let mut client_state = client.borrow_mut();
                let window = get_window(&mut client_state, &child);
                drop(client_state);

                if let Some(child) = window {
                    child.close();
                }
            }
        }
        self.events.close();
    }

    pub(crate) fn set_focused(&self, focus: bool) {
        {
            let mut state = self.state.borrow_mut();
            if state.common.active == focus {
                return;
            }
            state.common.set_active(focus);
        }
        self.callbacks
            .active_status_change
            .with(|callback| callback(focus));
    }

    fn report_display_changed(&self) {
        self.callbacks.display_changed.with(|callback| callback());
    }

    /// Gives a new window the scale that all outputs have. The compositor names the window's own
    /// output only after the first frame, which would otherwise be drawn for a scale of 1.
    pub(super) fn expect_output_scale(&self, scale: i32) {
        let state = self.state.borrow();
        let scale_source = SurfaceScaleSource::for_surface(
            state.surface.version(),
            state.globals.fractional_scale_manager().is_some(),
        );
        if scale_source != SurfaceScaleSource::Output {
            return;
        }
        state.surface.set_buffer_scale(scale);
        drop(state);
        self.rescale(scale as f32);
    }

    /// Updates the window's copy of an output it is on after the compositor
    /// changes the output's properties, such as its mode or scale.
    pub(crate) fn handle_output_changed(&self, id: &ObjectId, output: &Output) {
        let mut state = self.state.borrow_mut();
        let Some(entered) = state.outputs.get_mut(id) else {
            return;
        };
        *entered = Some(output.clone());
        if let Some((display_id, display)) = &mut state.display
            && display_id == id
        {
            *display = output.clone();
        }
        drop(state);
        self.outputs_changed(None);
    }

    fn report_visibility(&self, visibility: WindowVisibility) {
        self.callbacks
            .visibility_change
            .with(|callback| callback(visibility));
    }

    pub(crate) fn set_appearance(&mut self, appearance: WindowAppearance) {
        self.state.borrow_mut().appearance = appearance;

        self.callbacks
            .appearance_changed
            .with(|callback| callback());
    }

    pub(crate) fn primary_output_scale(&self) -> i32 {
        let mut state = self.state.borrow_mut();
        state.primary_output_scale().unwrap_or_else(|| {
            state
                .display
                .as_ref()
                .map_or(1, |(_, output)| output.scale.max(1))
        })
    }
}

fn extract_states<'a, S: TryFrom<u32> + 'a>(states: &'a [u8]) -> impl Iterator<Item = S> + 'a
where
    <S as TryFrom<u32>>::Error: 'a,
{
    states
        .chunks_exact(4)
        .flat_map(TryInto::<[u8; 4]>::try_into)
        .map(u32::from_ne_bytes)
        .flat_map(S::try_from)
}

impl rwh::HasWindowHandle for WaylandWindow {
    fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let surface = self.0.surface().id().as_ptr() as *mut libc::c_void;
        let c_ptr = NonNull::new(surface).ok_or(rwh::HandleError::Unavailable)?;
        let handle = rwh::WaylandWindowHandle::new(c_ptr);
        let raw_handle = rwh::RawWindowHandle::Wayland(handle);
        Ok(unsafe { rwh::WindowHandle::borrow_raw(raw_handle) })
    }
}

impl rwh::HasDisplayHandle for WaylandWindow {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        let display = self
            .0
            .surface()
            .backend()
            .upgrade()
            .ok_or(rwh::HandleError::Unavailable)?
            .display_ptr() as *mut libc::c_void;

        let c_ptr = NonNull::new(display).ok_or(rwh::HandleError::Unavailable)?;
        let handle = rwh::WaylandDisplayHandle::new(c_ptr);
        let raw_handle = rwh::RawDisplayHandle::Wayland(handle);
        Ok(unsafe { rwh::DisplayHandle::borrow_raw(raw_handle) })
    }
}

impl PlatformWindow for WaylandWindow {
    crate::linux::window::platform_window_methods!();

    gpui::if_x11! {
        fn map_window(&mut self) -> anyhow::Result<()> {
            Ok(())
        }
    }

    fn is_maximized(&self) -> bool {
        self.borrow().maximized
    }

    fn window_bounds(&self) -> WindowBounds {
        let state = self.borrow();
        if state.fullscreen {
            WindowBounds::Fullscreen(state.window_bounds)
        } else if state.maximized {
            WindowBounds::Maximized(state.window_bounds)
        } else {
            drop(state);
            WindowBounds::Windowed(self.bounds())
        }
    }

    fn inner_window_bounds(&self) -> WindowBounds {
        let state = self.borrow();
        let inset = state.inset();
        if state.fullscreen {
            WindowBounds::Fullscreen(state.window_bounds.inset(inset))
        } else if state.maximized {
            WindowBounds::Maximized(state.window_bounds.inset(inset))
        } else {
            WindowBounds::Windowed(inset_by_tiling(state.bounds, inset, state.tiling))
        }
    }

    fn content_size(&self) -> Size<Pixels> {
        self.borrow().bounds.size
    }

    fn resize(&mut self, size: Size<Pixels>) {
        let size = whole_surface_size(size);
        let mut state = self.borrow_mut();
        state.fix_size(size);

        if let WaylandSurfaceState::LayerShell(layer) = &mut state.surface_state {
            layer.request_size(size);
            // Wait for configure before changing the drawable size.
            state.surface.commit();
            return;
        }

        // The compositor chose the size, and xdg-shell requires a maximized window to keep it.
        if state.maximized || state.fullscreen {
            return;
        }

        // A popup's placement is the compositor's, so a resize re-runs the positioner and the
        // configure reply drives the buffer resize. Before the first configure the popup is
        // unmapped and cannot reposition, so that configure asks for the size.
        if matches!(state.surface_state, WaylandSurfaceState::Popup(_)) {
            if !self.0.is_configured() {
                state.window_bounds.size = size;
            } else {
                let parent_geometry = state
                    .parent
                    .as_ref()
                    .map(|parent| parent.window_geometry())
                    .unwrap_or_default();
                // The compositor places the popup without its shadow.
                let geometry = inset_by_tiling(
                    Bounds::new(Point::default(), size),
                    state.inset(),
                    state.tiling,
                );
                state.surface_state.reposition_popup(
                    &state.globals,
                    geometry.size,
                    parent_geometry,
                );
            }
            return;
        }

        // The size to restore after the window was maximized or fullscreen.
        state.window_bounds.size = size;

        // Keep window geometry consistent with configure handling. On Wayland, window geometry is
        // surface-local: resizing should not attempt to translate the window; the compositor
        // controls placement. We also account for client-side decoration insets and tiling.
        state.set_window_geometry(size);

        if state.pending_client_resize.replace(size).is_some() {
            return;
        }

        let state_ptr = self.0.clone();
        state
            .globals
            .executor
            .spawn(async move {
                let mut state = state_ptr.state.borrow_mut();
                let Some(size) = state.pending_client_resize.take() else {
                    return;
                };
                // Пока запрос ждал, configure мог повторно отправить геометрию текущей поверхности.
                state.set_window_geometry(size);
                if size != state.bounds.size {
                    // Not every compositor answers.
                    if state.unanswered_resizes.len() == MAX_UNANSWERED_RESIZES {
                        state.unanswered_resizes.remove(0);
                    }
                    state.unanswered_resizes.push(size);
                }
                drop(state);
                state_ptr.resize(size);
            })
            .detach();
    }

    fn set_min_size(&mut self, size: Option<Size<Pixels>>) {
        let mut state = self.borrow_mut();
        let WaylandSurfaceState::Xdg(xdg) = &mut state.surface_state else {
            return;
        };
        xdg.min_size = size
            .map(|size| {
                let (width, height) = clamp_wayland_min_size(size);
                gpui::size(px(width as f32), px(height as f32))
            })
            .unwrap_or_default();
        if state
            .globals
            .fixed_sizes
            .borrow()
            .contains_key(&state.surface.id())
            || state.is_maximized_or_fullscreen()
        {
            return;
        }
        state.limit_size();
        state.surface.commit();
    }

    fn scale_factor(&self) -> f32 {
        self.borrow().scale
    }

    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        let state = self.borrow();
        // The compositor only names the window's output after mapping it. With
        // one output the window can only be there, so don't wait for `enter`.
        let (id, display) = state
            .display
            .clone()
            .or_else(|| state.client.sole_output())?;
        Some(Rc::new(WaylandDisplay {
            id,
            name: display.name.clone(),
            bounds: display.bounds(state.scale),
            refresh_interval: display.refresh_interval,
        }))
    }

    fn mouse_position(&self) -> Point<Pixels> {
        let client = self.borrow().client.get_client();
        let position = client.borrow().mouse_position_in(&self.0);
        // The compositor only says where the pointer is while it is over a window. Anything
        // inside of this one would be hovered, so answer with a point outside of it.
        position.unwrap_or(point(px(-1.0), px(-1.0)))
    }

    fn modifiers(&self) -> Modifiers {
        self.borrow().client.get_client().borrow().modifiers
    }

    fn capslock(&self) -> Capslock {
        self.borrow().client.get_client().borrow().capslock
    }

    fn set_text_input_configuration(&mut self, configuration: gpui::TextInputConfiguration) {
        let client = {
            let mut state = self.borrow_mut();
            state.content_hint = content_hint(&configuration);
            state.client.clone()
        };
        client.update_content_type();
    }

    fn text_input_state_changed(&self, change: gpui::TextInputStateChange) {
        match change {
            gpui::TextInputStateChange::FocusLost => {
                let (active, client) = {
                    let mut state = self.borrow_mut();
                    if state.common.active {
                        state.ime_focus = None;
                    }
                    (state.common.active, state.client.clone())
                };
                if active && client.ime_enabled() == Some(true) {
                    client.disable_ime();
                }
            }
            gpui::TextInputStateChange::FocusGained
            | gpui::TextInputStateChange::SelectionChanged
            | gpui::TextInputStateChange::ContentChanged => {}
        }
    }

    fn activate(&self) {
        self.0.activate();
    }

    fn request_attention(&self) {
        let state = self.borrow();
        if state.common.active {
            return;
        }
        // A token asked for with no press's serial, as `activate` does when there was
        // none: KWin and Mutter then mark the window as demanding attention instead of
        // giving it focus. A serial from a recent press could let it take focus away from
        // where the user is typing.
        if let Some(activation) = &state.globals.activation {
            let token = activation.get_activation_token(
                &state.globals.qh,
                PendingActivation::Window(state.surface.id()),
            );
            if let Some(app_id) = state.app_id.clone() {
                token.set_app_id(wayland_string(&app_id));
            }
            token.set_surface(&state.surface);
            token.commit();
        }
    }

    fn set_title(&mut self, title: &str) {
        let mut state = self.borrow_mut();
        if let Some(toplevel) = state.surface_state.toplevel() {
            toplevel.set_title(wayland_string(title));
            title.clone_into(&mut state.title);
        }
    }

    fn set_app_id(&mut self, app_id: &str) {
        let mut state = self.borrow_mut();
        if let Some(toplevel) = state.surface_state.toplevel() {
            toplevel.set_app_id(wayland_string(app_id));
        }
        state.app_id = Some(app_id.to_owned());
    }

    fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance) {
        let mut state = self.borrow_mut();
        if state.common.background_appearance == background_appearance {
            return;
        }
        state.common.background_appearance = background_appearance;
        update_window(state);
        self.0.request_redraw();
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        let state = self.borrow();
        state.has_horizontal_subpixels
            && state
                .common
                .renderer
                .as_ref()
                .is_some_and(Renderer::supports_subpixel_text)
    }

    fn minimize(&self) {
        if let Some(toplevel) = self.borrow().surface_state.toplevel() {
            toplevel.set_minimized();
        }
    }

    /// Does what the desktop does when a title bar is clicked twice.
    fn titlebar_double_click(&self, is_resizable: bool, is_minimizable: bool) {
        let client = self.borrow().client.clone();
        match client.titlebar_double_click() {
            TitlebarDoubleClick::Maximize if is_resizable => self.zoom(),
            TitlebarDoubleClick::Minimize if is_minimizable => self.minimize(),
            TitlebarDoubleClick::Maximize
            | TitlebarDoubleClick::Minimize
            | TitlebarDoubleClick::Nothing => {}
        }
    }

    fn zoom(&self) {
        let state = self.borrow();
        // The compositor keeps the request until the window leaves fullscreen.
        if state.fullscreen {
            return;
        }
        if let Some(toplevel) = state.surface_state.toplevel() {
            if !state.maximized {
                toplevel.set_maximized();
            } else {
                toplevel.unset_maximized();
            }
        }
    }

    fn toggle_fullscreen(&self) {
        if !self.is_fullscreen() {
            self.borrow().lift_size_limits();
        }
        let state = self.borrow();
        match &state.surface_state {
            WaylandSurfaceState::Xdg(xdg_state) => {
                if !state.fullscreen {
                    xdg_state.set_fullscreen(state.display.as_ref().map(|(id, _)| id));
                } else {
                    xdg_state.toplevel.unset_fullscreen();
                }
            }
            WaylandSurfaceState::LayerShell(_) | WaylandSurfaceState::Popup(_) => {}
        }
    }

    fn is_fullscreen(&self) -> bool {
        self.borrow().fullscreen
    }

    fn draw_if_changed(&self, scene: &Scene) -> gpui::DrawOutcome {
        let mut state = self.borrow_mut();
        let unchanged = !state.common.redraw_requested
            && !state.presentation.requires_presentation()
            && state
                .common
                .renderer
                .as_ref()
                .is_some_and(|renderer| renderer.shows(scene));
        if !unchanged {
            drop(state);
            return self.draw(scene);
        }

        // As after a presented frame, the compositor paces the next one. The retry timer
        // would cap it at 60 Hz and keep a hidden window drawing.
        state.request_frame_callback();
        self.0.frame_loop.set(FrameLoop::AwaitingCallback);
        gpui::DrawOutcome::Unchanged
    }

    fn draw(&self, scene: &Scene) -> gpui::DrawOutcome {
        let mut state = self.borrow_mut();
        let state = &mut *state;
        let Some(renderer) = &mut state.common.renderer else {
            return gpui::DrawOutcome::Presented;
        };

        let raw_window = RawWindow {
            window: state.surface.id().as_ptr().cast::<std::ffi::c_void>(),
            display: state
                .surface
                .backend()
                .upgrade()
                .unwrap()
                .display_ptr()
                .cast::<std::ffi::c_void>(),
        };

        if renderer.device_lost() {
            if let Err(error) = renderer.recover(&raw_window) {
                crate::linux::gpu_recovery::GpuRecovery::log_attempt_error(&error);
                state.common.redraw_requested = false;
                state.client.schedule_gpu_recovery();
                return gpui::DrawOutcome::Presented;
            }

            state.common.redraw_requested = true;
            return gpui::DrawOutcome::Presented;
        }

        // Surface state changed during this GPUI tick is included in this presentation.
        state.common.redraw_requested = false;
        if state.pending_frame_callback.is_none() {
            let callback = state.surface.frame(&state.globals.qh, state.surface.id());
            state.pending_frame_callback = Some(callback);
        }
        if let Some(scale) = state.buffer_scale.take() {
            state.surface.set_buffer_scale(scale);
        }
        // Presenting commits the buffer together with the part of it that the frame covers. Without
        // a new buffer, the old one keeps its part: one outside of the buffer is a protocol error.
        let presented = if renderer.restore_surface(&raw_window) {
            let shown_crop = state.crop;
            let crop = renderer.frame_crop();
            set_crop(state.viewport.as_ref(), &mut state.crop, crop);
            let presented = renderer.draw(scene);
            if !presented {
                set_crop(state.viewport.as_ref(), &mut state.crop, shown_crop);
            }
            presented
        } else {
            false
        };
        let is_cpu = renderer.cpu_surface().is_some();
        if renderer.needs_redraw() {
            state.common.redraw_requested = true;
        }
        if presented {
            state.presentation = PresentationState::Presented;
            self.0.frame_loop.set(FrameLoop::AwaitingCallback);
            self.0.keep_buffers_while(state.common.visibility, state);
            gpui::DrawOutcome::Presented
        } else {
            state.presentation = state.presentation.failed();
            self.0.frame_loop.set(FrameLoop::PresentationFailed);
            if is_cpu {
                gpui::DrawOutcome::Deferred
            } else {
                gpui::DrawOutcome::Presented
            }
        }
    }

    fn show_window_menu(&self, position: Point<Pixels>) {
        let state = self.borrow();
        let serial = state.client.get_serial(SerialKind::MousePress);
        if let Some(toplevel) = state.surface_state.toplevel() {
            toplevel.show_window_menu(
                &state.client.seat(),
                serial.as_raw(),
                f32::from(position.x) as i32,
                f32::from(position.y) as i32,
            );
        }
    }

    fn start_window_move(&self) {
        let state = self.borrow();
        if !state.is_movable {
            return;
        }
        let serial = state.client.get_serial(SerialKind::MousePress);
        if let Some(toplevel) = state.surface_state.toplevel() {
            toplevel._move(&state.client.seat(), serial.as_raw());
        }
    }

    fn can_start_external_drag(&self) -> bool {
        true
    }

    fn start_external_drag(&self, payload: &ExternalDragPayload) -> bool {
        let state = self.borrow();
        state.client.start_external_drag(&state.surface, payload)
    }

    fn start_window_resize(&self, edge: gpui::ResizeEdge) {
        let state = self.borrow();
        if let Some(toplevel) = state.surface_state.toplevel() {
            toplevel.resize(
                &state.client.seat(),
                state.client.get_serial(SerialKind::MousePress).as_raw(),
                edge.to_xdg(),
            )
        }
    }

    fn set_exclusive_zone(&self, zone: Pixels) {
        let state = self.borrow();
        if state
            .surface_state
            .set_exclusive_zone(f32::from(zone) as i32)
        {
            // Commit to apply it immediately, otherwise it only takes effect
            // on the next frame.
            state.surface.commit();
        }
    }

    fn set_exclusive_edge(&self, edge: Anchor) {
        let state = self.borrow();
        if state.surface_state.set_exclusive_edge(edge) {
            // Commit to apply it immediately, otherwise it only takes effect
            // on the next frame.
            state.surface.commit();
        }
    }

    fn set_input_region(&self, region: Option<&[Bounds<Pixels>]>) {
        let state = self.borrow();
        match InputRegion::from_bounds(region).scaled_bounds(1.0) {
            // No region means the whole surface receives input.
            None => state.surface.set_input_region(None),
            // A region restricts input to its rectangles. An empty region
            // receives no input at all.
            Some(rects) => {
                let wl_region = state
                    .globals
                    .compositor
                    .create_region(&state.globals.qh, ());
                for rect in rects {
                    wl_region.add(
                        rect.origin.x.0,
                        rect.origin.y.0,
                        rect.size.width.0,
                        rect.size.height.0,
                    );
                }
                state.surface.set_input_region(Some(&wl_region));
                wl_region.destroy();
            }
        }

        // Commit so the new input region applies immediately. Otherwise it
        // waits for the next frame, which could be the very click we want to
        // allow passing through.
        state.surface.commit();
    }

    fn window_decorations(&self) -> Decorations {
        let state = self.borrow();
        match state.decorations {
            WindowDecorations::Server => Decorations::Server,
            WindowDecorations::Client => Decorations::Client {
                tiling: state.tiling,
            },
        }
    }

    fn request_decorations(&self, decorations: WindowDecorations) {
        let state = self.borrow();
        if let Some(decoration) = state.surface_state.decoration() {
            decoration.set_mode(decorations.to_xdg());
        } else if decorations == WindowDecorations::Server {
            log::info!(
                "Server-side decorations requested, but the Wayland server does not support them. Falling back to client-side decorations."
            );
        }
    }

    fn window_controls(&self) -> WindowControls {
        let state = self.borrow();
        WindowControls {
            maximize: state.window_controls.maximize && state.is_resizable,
            minimize: state.window_controls.minimize && state.is_minimizable,
            ..state.window_controls
        }
    }

    fn set_client_inset(&self, inset: Pixels) {
        // The compositor only takes whole sizes, with and without the shadow.
        let inset = inset.round();
        let mut state = self.borrow_mut();
        if Some(inset) != state.client_inset {
            state.client_inset = Some(inset);
            // The first configure sets the geometry of a window that is still opening.
            if self.0.is_configured() {
                let size = state.pending_client_resize.unwrap_or(state.bounds.size);
                state.set_window_geometry(size);
            }
            update_window(state);
            self.0.request_redraw();
            self.borrow().limit_size();
        }
    }

    fn set_client_corner_radii(&self, radii: Corners<Pixels>) {
        let mut state = self.borrow_mut();
        if radii != state.client_corner_radii {
            state.client_corner_radii = radii;
            update_window(state);
            self.0.request_redraw();
        }
    }

    fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        let state = self.borrow();
        if !state.common.active {
            return;
        }
        state.client.update_ime_position(bounds);
    }

    fn play_system_bell(&self) {
        let state = self.borrow();
        let surface = if state.surface_state.toplevel().is_some() {
            Some(&state.surface)
        } else {
            None
        };
        if let Some(bell) = state.globals.system_bell.as_ref() {
            bell.ring(surface);
        }
    }

    fn a11y_update_window_bounds(&self) {
        let mut state = self.borrow_mut();
        let (size, scale) = (state.bounds.size, state.scale);
        // Wayland doesn't tell where the window is, only how large it is.
        state
            .common
            .a11y
            .update_bounds(Bounds::new(Point::default(), size), scale);
    }
}

fn add_rounded_rect(
    area: Bounds<i32>,
    radii: Corners<Pixels>,
    mut add_rectangle: impl FnMut(i32, i32, i32, i32),
) {
    if area.size.width <= 0 || area.size.height <= 0 {
        return;
    }

    let clamp_radius = |radius: Pixels| {
        radius
            .to_i32()
            .max(0)
            .min(area.size.width / 2)
            .min(area.size.height / 2)
    };
    let top_left = clamp_radius(radii.top_left);
    let top_right = clamp_radius(radii.top_right);
    let bottom_left = clamp_radius(radii.bottom_left);
    let bottom_right = clamp_radius(radii.bottom_right);

    let corner_inset = |radius: i32, row: i32| {
        if row >= radius {
            return 0;
        }
        let y = f64::from(radius) - (f64::from(row) + 0.5);
        let x = (f64::from(radius).powi(2) - y * y).sqrt();
        (f64::from(radius) - x - 0.5).ceil() as i32
    };

    for (left_radius, right_radius, bottom) in [
        (top_left, top_right, false),
        (bottom_left, bottom_right, true),
    ] {
        for row in 0..left_radius.max(right_radius) {
            let left_inset = corner_inset(left_radius, row);
            let right_inset = corner_inset(right_radius, row);
            let width = area.size.width - left_inset - right_inset;
            if width <= 0 {
                continue;
            }
            let y = if bottom {
                area.origin.y + area.size.height - row - 1
            } else {
                area.origin.y + row
            };
            add_rectangle(area.origin.x + left_inset, y, width, 1);
        }
    }

    let top_height = top_left.max(top_right);
    let bottom_height = bottom_left.max(bottom_right);
    let height = area.size.height - top_height - bottom_height;
    if height > 0 {
        add_rectangle(
            area.origin.x,
            area.origin.y + top_height,
            area.size.width,
            height,
        );
    }
}

fn update_window(mut state: RefMut<WaylandWindowState>) {
    let opaque = !state.is_transparent();

    if let Some(renderer) = &mut state.common.renderer {
        renderer.update_transparency(!opaque);
    }

    let area = inset_by_tiling(
        state.bounds.map_origin(|_| px(0.0)),
        state.inset(),
        state.tiling,
    )
    .map(|value| value.to_i32())
    .map_size(|value| value.max(0));

    let region = state
        .globals
        .compositor
        .create_region(&state.globals.qh, ());

    // Client decorations include transparent shadows and antialiased corners,
    // so don't promise the compositor an opaque region.
    if state.common.background_appearance == WindowBackgroundAppearance::Opaque
        && state.decorations == WindowDecorations::Server
    {
        region.add(
            area.origin.x,
            area.origin.y,
            area.size.width,
            area.size.height,
        );

        // Promise the compositor that this region of the window surface
        // contains no transparent pixels. This allows the compositor to skip
        // updating whatever is behind the surface for better performance.
        state.surface.set_opaque_region(Some(&region));
    } else {
        state.surface.set_opaque_region(None);
    }

    // Prefer the ext-background-effect protocol, as it is DE agnostic and
    // replaces the deprecated kde-blur protocol, which is no longer supported
    // since KDE Plasma 6.7.
    // https://invent.kde.org/plasma/kwin/-/commit/7f9e0aa1cd2c2ab4fea1097800893b6f780089eb
    if let Some(ref background_effects_manager) = state.globals.background_effects_manager {
        if state.common.background_appearance == WindowBackgroundAppearance::Blurred {
            if state.background_effects.is_none() {
                log::debug!("Using ext-background-effect protocol");
                let background_effects = background_effects_manager.get_background_effect(
                    &state.surface,
                    &state.globals.qh,
                    (),
                );
                state.background_effects = Some(background_effects);
            }

            add_rounded_rect(area, state.client_corner_radii, |x, y, width, height| {
                region.add(x, y, width, height);
            });

            state
                .background_effects
                .as_ref()
                .unwrap()
                .set_blur_region(Some(&region));
        } else if let Some(background_effects) = state.background_effects.take() {
            background_effects.destroy();
        }
    } else if let Some(ref blur_manager) = state.globals.kde_blur_manager {
        if state.common.background_appearance == WindowBackgroundAppearance::Blurred {
            if state.kde_blur.is_none() {
                log::debug!("Using kde-blur protocol");
                let blur = blur_manager.create(&state.surface, &state.globals.qh, ());
                state.kde_blur = Some(blur);
            }
            add_rounded_rect(area, state.client_corner_radii, |x, y, width, height| {
                region.add(x, y, width, height);
            });
            let blur = state.kde_blur.as_ref().unwrap();
            // Without a region KWin blurs the shadow around the window too.
            blur.set_region(Some(&region));
            blur.commit();
        } else {
            blur_manager.unset(&state.surface);
            if let Some(b) = state.kde_blur.take() {
                b.release()
            }
        }
    }

    region.destroy();
}

pub(crate) trait WindowDecorationsExt {
    fn to_xdg(self) -> zxdg_toplevel_decoration_v1::Mode;
}

impl WindowDecorationsExt for WindowDecorations {
    fn to_xdg(self) -> zxdg_toplevel_decoration_v1::Mode {
        match self {
            WindowDecorations::Client => zxdg_toplevel_decoration_v1::Mode::ClientSide,
            WindowDecorations::Server => zxdg_toplevel_decoration_v1::Mode::ServerSide,
        }
    }
}

pub(crate) trait ResizeEdgeWaylandExt {
    fn to_xdg(self) -> xdg_toplevel::ResizeEdge;
}

impl ResizeEdgeWaylandExt for ResizeEdge {
    fn to_xdg(self) -> xdg_toplevel::ResizeEdge {
        match self {
            ResizeEdge::Top => xdg_toplevel::ResizeEdge::Top,
            ResizeEdge::TopRight => xdg_toplevel::ResizeEdge::TopRight,
            ResizeEdge::Right => xdg_toplevel::ResizeEdge::Right,
            ResizeEdge::BottomRight => xdg_toplevel::ResizeEdge::BottomRight,
            ResizeEdge::Bottom => xdg_toplevel::ResizeEdge::Bottom,
            ResizeEdge::BottomLeft => xdg_toplevel::ResizeEdge::BottomLeft,
            ResizeEdge::Left => xdg_toplevel::ResizeEdge::Left,
            ResizeEdge::TopLeft => xdg_toplevel::ResizeEdge::TopLeft,
        }
    }
}

impl InProgressConfigure {
    fn toplevel(width: i32, height: i32, states: &[u8]) -> Self {
        let mut configure = Self {
            size: (width != 0 || height != 0).then(|| size(px(width as f32), px(height as f32))),
            fullscreen: false,
            maximized: false,
            resizing: false,
            visibility: WindowVisibility::Visible,
            tiling: Tiling::default(),
        };
        for state in extract_states::<xdg_toplevel::State>(states) {
            match state {
                xdg_toplevel::State::Maximized => configure.maximized = true,
                xdg_toplevel::State::Fullscreen => configure.fullscreen = true,
                xdg_toplevel::State::Resizing => configure.resizing = true,
                xdg_toplevel::State::Suspended => configure.visibility = WindowVisibility::Hidden,
                xdg_toplevel::State::TiledTop => configure.tiling.top = true,
                xdg_toplevel::State::TiledLeft => configure.tiling.left = true,
                xdg_toplevel::State::TiledRight => configure.tiling.right = true,
                xdg_toplevel::State::TiledBottom => configure.tiling.bottom = true,
                _ => {}
            }
        }
        if configure.fullscreen || configure.maximized {
            configure.tiling = Tiling::tiled();
            configure.size = configure.size.filter(|_| width != 0 && height != 0);
        }
        configure
    }

    /// The outer size of a window that this configure leaves neither maximized nor fullscreen.
    /// `saved` is the size it last had in that state.
    fn windowed_size(
        &self,
        inset: Pixels,
        was_maximized: bool,
        was_fullscreen: bool,
        saved: Size<Pixels>,
    ) -> Option<Size<Pixels>> {
        // Fall back to the saved outer size only where the compositor gave no geometry.
        let Some(geometry) = self.size else {
            return (was_maximized || was_fullscreen).then_some(saved);
        };
        let mut outer = geometry;
        if !self.tiling.top {
            outer.height += inset;
        }
        if !self.tiling.bottom {
            outer.height += inset;
        }
        if !self.tiling.left {
            outer.width += inset;
        }
        if !self.tiling.right {
            outer.width += inset;
        }
        if geometry.width == Pixels::ZERO {
            outer.width = saved.width;
        }
        if geometry.height == Pixels::ZERO {
            outer.height = saved.height;
        }
        Some(outer)
    }
}

/// Surface sizes are whole numbers in Wayland. A fraction would be drawn into a buffer that
/// does not match the window geometry and viewport destination, and resampled.
fn whole_surface_size(size: Size<Pixels>) -> Size<Pixels> {
    size.map(|length| px(length.as_f32().round()))
}

fn inset_by_tiling(mut bounds: Bounds<Pixels>, inset: Pixels, tiling: Tiling) -> Bounds<Pixels> {
    if !tiling.top {
        bounds.origin.y += inset;
        bounds.size.height -= inset;
    }
    if !tiling.bottom {
        bounds.size.height -= inset;
    }
    if !tiling.left {
        bounds.origin.x += inset;
        bounds.size.width -= inset;
    }
    if !tiling.right {
        bounds.size.width -= inset;
    }

    bounds
}

#[cfg(test)]
pub(super) mod test_window;

#[cfg(test)]
mod toplevel_size_tests {
    use super::*;

    #[test]
    fn clamps_min_size_non_negative() {
        assert_eq!(clamp_wayland_min_size(size(px(-10.0), px(-1.0))), (0, 0));
        assert_eq!(
            clamp_wayland_min_size(size(px(f32::NAN), px(f32::NEG_INFINITY))),
            (0, 0)
        );
        assert_eq!(
            clamp_wayland_min_size(size(px(320.0), px(240.0))),
            (320, 240)
        );
    }

    #[test]
    fn first_unmaximize_configure_prefers_compositor_geometry() {
        let restore = size(px(1280.), px(860.));
        let inset = px(10.);
        let previous = InProgressConfigure::toplevel(
            3200,
            1800,
            &(xdg_toplevel::State::Maximized as u32).to_ne_bytes(),
        );
        let resizing = (xdg_toplevel::State::Resizing as u32).to_ne_bytes();
        let resize = InProgressConfigure::toplevel(3042, 1670, &resizing);
        assert_eq!(
            resize.windowed_size(inset, previous.maximized, previous.fullscreen, restore),
            Some(size(px(3062.), px(1690.)))
        );

        let unspecified = InProgressConfigure::toplevel(0, 0, &[]);
        assert_eq!(
            unspecified.windowed_size(inset, previous.maximized, previous.fullscreen, restore),
            Some(restore)
        );
    }

    #[test]
    fn leaving_fullscreen_without_a_size_restores_the_windowed_one() {
        let saved = size(px(800.), px(600.));
        let previous = InProgressConfigure::toplevel(
            1920,
            1080,
            &(xdg_toplevel::State::Fullscreen as u32).to_ne_bytes(),
        );
        let unspecified = InProgressConfigure::toplevel(0, 0, &[]);
        assert_eq!(
            unspecified.windowed_size(px(10.), previous.maximized, previous.fullscreen, saved),
            Some(saved)
        );

        // A window that was already windowed keeps the size it has.
        assert_eq!(
            unspecified.windowed_size(
                px(10.),
                unspecified.maximized,
                unspecified.fullscreen,
                saved
            ),
            None
        );
    }
}

#[cfg(test)]
mod popup_anchor_tests {
    use super::*;

    #[test]
    fn a_fractional_anchor_rect_keeps_its_edges() {
        // Device pixels divided by a scale factor of 1.5.
        let anchor = Bounds::new(
            point(px(32. / 3.), px(8. / 3.)),
            size(px(200. / 3.), px(20.)),
        );
        let parent = Bounds::new(Point::default(), size(px(400.), px(300.)));
        // The right edge is at 77.33 and the bottom at 22.67.
        assert_eq!(popup_anchor_rect(anchor, parent), (11, 3, 66, 20));

        // The geometry sent for a parent 400.7 wide ends at 400, and going past it is an error.
        let parent = Bounds::new(Point::default(), size(px(400.7), px(300.)));
        let anchor = Bounds::new(point(px(390.), px(0.)), size(px(20.), px(20.)));
        assert_eq!(popup_anchor_rect(anchor, parent), (390, 0, 10, 20));
    }
}

#[cfg(test)]
mod toplevel_scale_tests {
    use super::{DevicePixels, px, size, toplevel_scale, toplevel_viewport_size};

    #[test]
    fn fractional_scale_covers_the_last_column_of_the_buffer() {
        let scale = toplevel_scale(156);
        let logical_size = size(px(775.0), px(650.0));
        assert_eq!(
            logical_size.to_device_pixels(scale),
            size(DevicePixels(1008), DevicePixels(845))
        );
        assert!(775.0 * scale > 1007.5);
    }

    #[test]
    fn viewport_and_root_share_the_same_logical_size_before_scaling() {
        let scale = toplevel_scale(156);
        for (requested, logical, physical) in [
            (775.0_f32.next_down(), 774.0, 1006),
            (775.0, 775.0, 1008),
            ((1008.5_f64 / 1.3) as f32, 775.0, 1008),
            (776.0, 776.0, 1009),
        ] {
            let viewport = toplevel_viewport_size(size(px(requested), px(650.0)));
            assert_eq!(viewport.width, px(logical));
            assert_eq!(
                viewport.to_device_pixels(scale).width,
                DevicePixels(physical)
            );
            assert_eq!((logical * scale - 0.5).ceil() as i32, physical);
        }
    }

    #[test]
    fn toplevel_sizes_follow_wayland_rounding() {
        for numerator in 120..=480 {
            let scale = toplevel_scale(numerator);
            for length in [1, 5, 15, 75, 650, 774, 775, 776, 1024, 1920, 3840, 8191] {
                let exact = (length * numerator + 60) / 120;
                let logical_size = size(px(650.0), px(length as f32));
                assert_eq!(
                    logical_size.to_device_pixels(scale).height,
                    DevicePixels(exact as i32)
                );
            }
        }
        assert_eq!(toplevel_scale(120), 1.0);
        assert_eq!(toplevel_scale(150), 1.25);
        assert_eq!(toplevel_scale(240), 2.0);
    }
}

#[cfg(test)]
mod layer_shell_size_tests {
    use super::*;
    use std::os::unix::net::UnixStream;
    use wayland_client::Connection;

    fn panel(anchor: Anchor, requested: Size<Pixels>) -> WaylandLayerSurfaceState {
        // Exercise the layer role without a display server or a GPU.
        let (client, _server) = UnixStream::pair().unwrap();
        let connection = Connection::from_socket(client).unwrap();
        let surface =
            zwlr_layer_surface_v1::ZwlrLayerSurfaceV1::inert(connection.backend().downgrade());
        WaylandLayerSurfaceState::new(surface, anchor, requested)
    }

    #[test]
    fn only_opposite_anchors_allow_a_zero_axis() {
        let mut layer = panel(
            Anchor::LEFT | Anchor::RIGHT | Anchor::BOTTOM,
            size(px(0.), px(0.25)),
        );
        assert_eq!(layer.requested_size, size(0, 1));
        assert_eq!(
            layer.configured_size(1280, 720, size(px(1.), px(1.))),
            size(px(1280.), px(1.))
        );

        layer.request_size(size(px(400.), px(0.)));
        assert_eq!(layer.requested_size, size(400, 1));

        let layer = panel(Anchor::TOP | Anchor::BOTTOM, size(px(-1.), px(0.)));
        assert_eq!(layer.requested_size, size(1, 0));
    }

    #[test]
    fn full_output_configures_do_not_override_panel_height() {
        let layer = panel(Anchor::all(), size(px(0.), px(38.)));
        let mut drawable = size(px(1.), px(38.));
        for (width, height) in [(2560, 1440), (1920, 38), (1920, 1080)] {
            drawable = layer.configured_size(width, height, drawable);
            assert_eq!(drawable, size(px(width as f32), px(38.)));
        }
    }

    #[test]
    fn zero_suggestions_keep_only_the_unspecified_dimension() {
        let layer = panel(Anchor::all(), size(px(0.), px(0.)));
        let mut drawable = size(px(1.), px(1.));
        for (width, height, expected) in [
            (0, 0, size(px(1.), px(1.))),
            (0, 720, size(px(1.), px(720.))),
            (1280, 0, size(px(1280.), px(720.))),
            (0, 0, size(px(1280.), px(720.))),
        ] {
            drawable = layer.configured_size(width, height, drawable);
            assert_eq!(drawable, expected);
        }
    }

    #[test]
    fn resize_changes_which_dimensions_the_compositor_controls() {
        let mut layer = panel(Anchor::all(), size(px(0.), px(38.)));
        let mut drawable = layer.configured_size(1280, 38, size(px(1.), px(38.)));
        layer.request_size(size(px(400.), px(0.)));
        drawable = layer.configured_size(1280, 720, drawable);
        assert_eq!(drawable, size(px(400.), px(720.)));

        layer.request_size(size(px(800.), px(56.)));
        assert_eq!(
            layer.configured_size(0, 0, drawable),
            size(px(800.), px(56.))
        );
    }
}

#[cfg(test)]
mod layer_shell_exclusive_edge_tests {
    use super::*;
    use std::os::unix::net::UnixStream;
    use wayland_client::{
        Connection, delegate_noop,
        protocol::{wl_compositor, wl_registry},
    };
    use wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_shell_v1;

    struct State;
    delegate_noop!(State: ignore wl_registry::WlRegistry);
    delegate_noop!(State: ignore wl_compositor::WlCompositor);
    delegate_noop!(State: ignore wl_surface::WlSurface);
    delegate_noop!(State: ignore zwlr_layer_shell_v1::ZwlrLayerShellV1);
    delegate_noop!(State: ignore zwlr_layer_surface_v1::ZwlrLayerSurfaceV1);

    #[test]
    fn exclusive_edge_needs_layer_shell_version_5() {
        // A client gives its objects their versions, so no compositor has to answer.
        let (client, _server) = UnixStream::pair().unwrap();
        let connection = Connection::from_socket(client).unwrap();
        let queue = connection.new_event_queue::<State>();
        let handle = queue.handle();
        let registry = connection.display().get_registry(&handle, ());
        let compositor: wl_compositor::WlCompositor = registry.bind(1, 1, &handle, ());

        for (version, applied) in [(4, false), (5, true)] {
            let layer_shell: zwlr_layer_shell_v1::ZwlrLayerShellV1 =
                registry.bind(2, version, &handle, ());
            let layer_surface = layer_shell.get_layer_surface(
                &compositor.create_surface(&handle, ()),
                None,
                zwlr_layer_shell_v1::Layer::Top,
                "panel".into(),
                &handle,
                (),
            );
            assert_eq!(
                WaylandSurfaceState::apply_exclusive_edge(
                    &layer_surface,
                    Anchor::all(),
                    Anchor::TOP
                ),
                applied,
                "layer shell version {version}"
            );
        }
    }
}

#[cfg(test)]
mod fullscreen_output_tests {
    use super::*;
    use std::{io::Read as _, os::unix::net::UnixStream};
    use wayland_client::{
        Connection, delegate_noop,
        protocol::{wl_compositor, wl_registry},
    };
    use wayland_protocols::xdg::shell::client::xdg_wm_base;

    struct State;
    delegate_noop!(State: ignore wl_registry::WlRegistry);
    delegate_noop!(State: ignore wl_compositor::WlCompositor);
    delegate_noop!(State: ignore wl_output::WlOutput);
    delegate_noop!(State: ignore wl_surface::WlSurface);
    delegate_noop!(State: ignore xdg_wm_base::XdgWmBase);
    delegate_noop!(State: ignore xdg_surface::XdgSurface);
    delegate_noop!(State: ignore xdg_toplevel::XdgToplevel);

    #[test]
    fn long_titles_fit_into_one_message() {
        let (client, mut server) = UnixStream::pair().unwrap();
        let connection = Connection::from_socket(client).unwrap();
        let queue = connection.new_event_queue::<State>();
        let handle = queue.handle();
        let registry = connection.display().get_registry(&handle, ());
        let compositor: wl_compositor::WlCompositor = registry.bind(1, 1, &handle, ());
        let wm_base: xdg_wm_base::XdgWmBase = registry.bind(2, 1, &handle, ());
        let surface = compositor.create_surface(&handle, ());
        let toplevel = wm_base
            .get_xdg_surface(&surface, &handle, ())
            .get_toplevel(&handle, ());
        connection.flush().unwrap();
        let mut requests = vec![0; 32 * 1024];
        assert!(server.read(&mut requests).unwrap() > 0);

        for title in ["short".to_string(), "я".repeat(5000), "語".repeat(3000)] {
            toplevel.set_title(wayland_string(&title));
            connection.flush().unwrap();
            let received = server.read(&mut requests).unwrap();
            // The object, the size with the request, the length of the text, and the text.
            let word = |ix: usize| {
                let bytes = requests[ix * 4..].first_chunk().unwrap();
                u32::from_ne_bytes(*bytes) as usize
            };
            let (size, length) = (word(1) >> 16, word(2));
            assert_eq!(received, size);
            assert!(size <= 4096, "a message of {size} bytes");
            let sent = str::from_utf8(&requests[12..12 + length - 1]).unwrap();
            assert!(title.starts_with(sent));
            assert!(sent.len() >= title.len().min(3990), "only {}", sent.len());
        }
    }

    #[test]
    fn windows_open_fullscreen_on_their_display() {
        // A client names its objects, so no compositor has to answer.
        let (client, mut server) = UnixStream::pair().unwrap();
        let connection = Connection::from_socket(client).unwrap();
        let queue = connection.new_event_queue::<State>();
        let handle = queue.handle();
        let registry = connection.display().get_registry(&handle, ());
        let compositor: wl_compositor::WlCompositor = registry.bind(1, 1, &handle, ());
        let wm_base: xdg_wm_base::XdgWmBase = registry.bind(2, 1, &handle, ());
        let output: wl_output::WlOutput = registry.bind(3, 3, &handle, ());

        let surface = compositor.create_surface(&handle, ());
        let xdg_surface = wm_base.get_xdg_surface(&surface, &handle, ());
        let window = WaylandXdgSurfaceState {
            toplevel: xdg_surface.get_toplevel(&handle, ()),
            xdg_surface,
            decoration: None,
            dialog: None,
            target_output: Some(output.clone()),
            min_size: Size::default(),
            configure_bounds: None,
        };

        // The request has one argument, the output, or 0 to let the compositor choose.
        let mut requested_output = |display: Option<&ObjectId>| {
            window.set_fullscreen(display);
            connection.flush().unwrap();
            let mut requests = [0; 4096];
            let length = server.read(&mut requests).unwrap();
            let argument = requests[..length].last_chunk().unwrap();
            u32::from_ne_bytes(*argument)
        };

        assert_eq!(requested_output(None), output.id().protocol_id());

        // The user may have moved the window since it was opened.
        let current = output.id();
        assert_eq!(requested_output(Some(&current)), 0);

        output.release();
        assert_eq!(requested_output(None), 0, "disconnected display");
    }
}

#[cfg(test)]
mod presentation_state_tests {
    use super::PresentationState;

    #[test]
    fn failure_tracks_whether_the_surface_has_presented() {
        assert_eq!(
            PresentationState::Unpresented.failed(),
            PresentationState::RetryBeforeFirstPresent
        );
        assert_eq!(
            PresentationState::RetryBeforeFirstPresent.failed(),
            PresentationState::RetryBeforeFirstPresent
        );
        assert_eq!(
            PresentationState::Presented.failed(),
            PresentationState::RetryAfterPresent
        );
        assert_eq!(
            PresentationState::RetryAfterPresent.failed(),
            PresentationState::RetryAfterPresent
        );
    }

    #[test]
    fn only_retry_states_require_presentation() {
        assert!(!PresentationState::Unpresented.requires_presentation());
        assert!(!PresentationState::Presented.requires_presentation());
        assert!(PresentationState::RetryBeforeFirstPresent.requires_presentation());
        assert!(PresentationState::RetryAfterPresent.requires_presentation());
    }
}

#[cfg(test)]
mod rounded_rect_tests {
    use super::add_rounded_rect;
    use gpui::{Bounds, Corners, Pixels, point, px, size};

    fn rectangles(area: Bounds<i32>, radii: Corners<Pixels>) -> Vec<(i32, i32, i32, i32)> {
        let mut rectangles = Vec::new();
        add_rounded_rect(area, radii, |x, y, width, height| {
            rectangles.push((x, y, width, height));
        });
        rectangles
    }

    #[test]
    fn square_corners() {
        let area = Bounds::new(point(10, 20), size(8, 8));
        assert_eq!(rectangles(area, Corners::default()), vec![(10, 20, 8, 8)]);
    }

    #[test]
    fn independent_corners() {
        let area = Bounds::new(point(10, 20), size(8, 8));
        let radii = Corners {
            top_left: px(4.0),
            top_right: px(0.0),
            bottom_left: px(0.0),
            bottom_right: px(4.0),
        };
        assert_eq!(
            rectangles(area, radii),
            vec![
                (12, 20, 6, 1),
                (11, 21, 7, 1),
                (10, 22, 8, 1),
                (10, 23, 8, 1),
                (10, 27, 6, 1),
                (10, 26, 7, 1),
                (10, 25, 8, 1),
                (10, 24, 8, 1),
            ]
        );
    }

    #[test]
    fn clamps_radii() {
        let area = Bounds::new(point(10, 20), size(10, 6));
        assert_eq!(
            rectangles(area, Corners::all(px(100.0))),
            rectangles(area, Corners::all(px(3.0)))
        );
        assert_eq!(
            rectangles(area, Corners::all(px(-1.0))),
            rectangles(area, Corners::default())
        );
    }

    #[test]
    fn empty_area() {
        for dimensions in [size(0, 10), size(10, 0), size(-1, 10), size(10, -1)] {
            let area = Bounds::new(point(10, 20), dimensions);
            assert!(rectangles(area, Corners::all(px(4.0))).is_empty());
        }
    }
}

#[cfg(test)]
mod surface_scale_tests {
    use super::{SurfaceScaleSource, wl_surface};

    #[test]
    fn selects_scale_source_for_surface_version() {
        let preferred_buffer_version = wl_surface::EVT_PREFERRED_BUFFER_SCALE_SINCE;
        for version in wl_surface::REQ_SET_BUFFER_SCALE_SINCE..=preferred_buffer_version {
            assert_eq!(
                SurfaceScaleSource::for_surface(version, true),
                SurfaceScaleSource::Fractional,
            );
        }
        for version in wl_surface::REQ_SET_BUFFER_SCALE_SINCE..preferred_buffer_version {
            assert_eq!(
                SurfaceScaleSource::for_surface(version, false),
                SurfaceScaleSource::Output,
            );
        }
        assert_eq!(
            SurfaceScaleSource::for_surface(preferred_buffer_version, false),
            SurfaceScaleSource::PreferredBuffer,
        );
    }
}
