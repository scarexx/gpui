#![deny(unsafe_op_in_unsafe_fn)]

pub(crate) mod direct_manipulation;
mod drag_picture;
mod events;
mod registry;
mod touch;
mod touch_keyboard;

pub(crate) mod cover;

use std::{
    cell::{Cell, RefCell},
    num::{NonZeroIsize, NonZeroU32},
    path::PathBuf,
    rc::{Rc, Weak},
    sync::{
        Arc, Once,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use anyhow::{Context as _, Result};
use futures::channel::oneshot::Receiver;
use gpui_util::ResultExt;
use raw_window_handle as rwh;
use smallvec::SmallVec;
use windows::{
    Win32::{
        Foundation::*,
        Graphics::Dwm::*,
        Graphics::Gdi::*,
        System::{
            Com::*, Diagnostics::Debug::MessageBeep, LibraryLoader::*, Ole::*, SystemServices::*,
        },
        UI::{Controls::*, HiDpi::*, Input::KeyboardAndMouse::*, Shell::*, WindowsAndMessaging::*},
    },
    core::*,
};

use crate::clipboard::{DropFiles, text_formats, with_file_names};
use crate::display::{
    WindowsDisplay, available_monitors, get_monitor_info, get_scale_factor_for_monitor,
};
use crate::dropped_content::{Dropped, Received, has_delivered};
use crate::graphics::{GraphicsRenderer, WindowGraphics};
use crate::keyboard::{current_capslock, current_modifiers};
use crate::messages::{
    WM_GPUI_FORCE_UPDATE_WINDOW, WM_GPUI_SHOW_WINDOW_MENU, WM_GPUI_START_EXTERNAL_DRAG,
    WM_GPUI_START_WINDOW_DRAG,
};
use crate::platform::WindowsPlatformInner;
use crate::saved_bounds::displays_for_saved_bounds;
use crate::system_settings::WindowsSystemSettings;
use crate::util::{
    configure_dwm_dark_mode, get_window_long, logical_point, null_terminated, set_window_long,
    windows_build_number,
};
use crate::window::direct_manipulation::DirectManipulationHandler;
use crate::window::events::ime_caret_rect;
use gpui::*;

pub(crate) use registry::WindowRegistry;

/// Shared by the windows of one platform, independent of the current GPU session.
pub(crate) struct WindowResources {
    registry: Rc<WindowRegistry>,
    platform: Weak<WindowsPlatformInner>,
    executor: ForegroundExecutor,
    platform_window_handle: HWND,
    validation_number: usize,
    icon: HICON,
    drop_target_helper: IDropTargetHelper,
    windows_build_number: u32,
    draw_coordinator: DrawCoordinator,
}

impl WindowResources {
    pub(crate) fn new(
        platform: &Rc<WindowsPlatformInner>,
        executor: ForegroundExecutor,
        platform_window_handle: HWND,
        validation_number: usize,
        registry: Rc<WindowRegistry>,
        icon: HICON,
    ) -> Result<Rc<Self>> {
        // SAFETY: The platform initialized OLE on this UI thread before creating windows.
        let drop_target_helper = unsafe {
            CoCreateInstance(&CLSID_DragDropHelper, None, CLSCTX_INPROC_SERVER)
                .context("Error creating drop target helper.")?
        };
        Ok(Rc::new(Self {
            platform: Rc::downgrade(platform),
            executor,
            platform_window_handle,
            validation_number,
            registry,
            icon,
            drop_target_helper,
            windows_build_number: windows_build_number(),
            draw_coordinator: DrawCoordinator::new(),
        }))
    }
}

/// Coordinates window draws on the UI thread. While window A is drawing,
/// a re-entrant paint request for window B must be deferred.
struct DrawCoordinator {
    /// Whether some window is currently inside `draw_window`. Win32 can
    /// re-enter the window procedure while a draw is in progress (e.g.
    /// cross-thread `SendMessage` dispatch during message pumping, or modal
    /// message loops entered by COM calls), and drawing re-entrantly would
    /// nest GPUI draws. Nested draws are wasted work whose output is
    /// immediately redrawn, so we defer them instead.
    drawing: Cell<bool>,
}

impl DrawCoordinator {
    fn new() -> Self {
        Self {
            drawing: Cell::new(false),
        }
    }

    fn try_begin_draw(&self) -> Option<DrawWindowGuard<'_>> {
        // This only covers the `draw_window` span (which extends past the GPUI
        // draw, through presentation and IME updates). Requests that arrive
        // re-entrantly during GPUI-initiated draws (e.g. key dispatch or
        // opening a window draws synchronously) are deferred by GPUI's
        // `on_request_frame` callback itself, which no-ops in that case.
        if self.drawing.get() {
            None
        } else {
            self.drawing.set(true);
            Some(DrawWindowGuard { coordinator: self })
        }
    }
}

struct DrawWindowGuard<'a> {
    coordinator: &'a DrawCoordinator,
}

impl Drop for DrawWindowGuard<'_> {
    fn drop(&mut self) {
        self.coordinator.drawing.set(false);
    }
}

struct WindowsWindow {
    inner: Rc<WindowsWindowInner>,
}

impl std::ops::Deref for WindowsWindow {
    type Target = WindowsWindowInner;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

struct WindowsWindowState {
    frame: Cell<Bounds<DevicePixels>>,
    client_size: Cell<Size<DevicePixels>>,
    min_size: Cell<Option<Size<Pixels>>>,
    restore: Cell<Option<Restore>>,
    border_offset: WindowBorderOffset,
    window_theme: RefCell<Option<Owned<HTHEME>>>,
    appearance: Cell<WindowAppearance>,
    background_appearance: Cell<WindowBackgroundAppearance>,
    touches: RefCell<Touches<()>>,
    touch_keyboard: touch_keyboard::TouchKeyboard,
    scale_factor: Cell<f32>,
    restore_from_minimized: Cell<Option<Box<dyn FnMut(RequestFrameOptions)>>>,
    buffer_release: RefCell<BufferRelease>,

    callbacks: Rc<WindowCallbacks>,
    frame_signal: Arc<PlatformFrameSignal>,
    pressed_key_names: RefCell<events::PressedKeyNames>,
    /// Set when GPUI wants a frame. The vsync worker clears it when it
    /// invalidates the window.
    frame_requested: Arc<AtomicBool>,
    ime_enabled: Cell<bool>,
    ime_composing: Cell<bool>,
    ime_cancelling: Cell<bool>,
    ime_focus: Cell<Option<FocusId>>,
    last_ime_caret: Cell<Option<RECT>>,
    pending_surrogate: Cell<Option<u16>>,
    /// The message loop has already offered the key that it dispatches now.
    key_was_offered: Cell<bool>,
    client_button_keys: Cell<Option<u16>>,
    blocked_file_drag: Cell<bool>,
    accepted_content: Cell<ExternalContentKinds>,
    last_reported_modifiers: Cell<Option<Modifiers>>,
    last_reported_capslock: Cell<Option<Capslock>>,
    mouse_exit_sent: Cell<bool>,
    /// Where a pen went out of reach. The system cursor stays there, although nothing points at it.
    pen_left_at: Cell<Option<Point<Pixels>>>,
    hovered: Cell<bool>,
    nc_button_pressed: Cell<bool>,
    mouse_tracking: Cell<Option<TRACKMOUSEEVENT_FLAGS>>,
    direct_manipulation: DirectManipulationHandler,

    renderer: RefCell<GraphicsRenderer>,
    /// Set when the next `draw_window` call must be treated as a forced
    /// render. Used after a GPU device-lost recovery, where the next frame
    /// must both re-enable drawing (via `mark_drawable`) and bypass the GPUI
    /// view cache (which would otherwise replay stale atlas tile references
    /// from the previous frame),
    /// and when a forced render was requested while another draw was in
    /// progress and had to be deferred.
    force_render_pending: Cell<bool>,

    click_state: ClickState,
    /// Windows owns the cursor on resize borders until the next WM_SETCURSOR.
    resizing_cursor: Cell<bool>,
    caption_button_press: Cell<CaptionButtonPress>,
    pending_capture_cancel: RefCell<Option<Task<()>>>,

    display: Cell<WindowsDisplay>,
    /// An explicit placement or a restore is already sized for the destination.
    /// WM_DPICHANGED must only adjust its invisible borders, not scale it again.
    pending_dpi_change_frame: Cell<Option<Bounds<DevicePixels>>>,
    pending_show: Cell<Option<SHOW_WINDOW_CMD>>,
    zoom_on_show: Cell<bool>,
    pending_minimize: Cell<Option<Task<()>>>,
    hwnd: HWND,
    a11y: A11yState,
    mouse_position: Cell<Point<Pixels>>,
    input_region: RefCell<InputRegion>,
    added_layered_for_input_region: Cell<bool>,
    /// The data of a drag that `start_external_drag` accepted, waiting for
    /// `WM_GPUI_START_EXTERNAL_DRAG` to start the OS drag outside of GPUI's update.
    pending_external_drag: RefCell<Option<PendingDrag>>,
    /// Whether text of this window is in an OS drag.
    is_dragging_text: Cell<bool>,
}

pub(crate) enum Activation {
    Application,
    Window,
}

pub(crate) struct WindowsWindowInner {
    hwnd: HWND,
    resources: Rc<WindowResources>,
    destroyed: Cell<bool>,
    pub(crate) dialog_owner: Rc<crate::dialog::DialogOwner>,
    state: WindowsWindowState,
    system_settings: WindowsSystemSettings,
    pub(crate) handle: AnyWindowHandle,
    hide_title_bar: bool,
    is_movable: bool,
    is_resizable: bool,
    is_minimizable: bool,
    modal_owner: Option<HWND>,
}

impl WindowsWindowState {
    fn new(
        hwnd: HWND,
        graphics: &WindowGraphics,
        restore: Option<Restore>,
        display: WindowsDisplay,
        min_size: Option<Size<Pixels>>,
        appearance: WindowAppearance,
        border_offset: WindowBorderOffset,
    ) -> Result<Self> {
        let scale_factor = {
            let monitor_dpi = unsafe { GetDpiForWindow(hwnd) } as f32;
            monitor_dpi / USER_DEFAULT_SCREEN_DPI as f32
        };
        let restore_from_minimized = None;
        let renderer = graphics.create_renderer(hwnd)?;
        let callbacks = Rc::default();
        let pending_surrogate = None;
        let last_reported_modifiers = None;
        let last_reported_capslock = None;
        let hovered = false;
        let click_state = ClickState::new();
        let caption_button_press = CaptionButtonPress::default();

        let direct_manipulation = DirectManipulationHandler::new(hwnd, scale_factor)
            .context("initializing Direct Manipulation")?;

        Ok(Self {
            frame: Cell::default(),
            client_size: Cell::default(),
            restore: Cell::new(restore),
            border_offset,
            window_theme: RefCell::new(None),
            appearance: Cell::new(appearance),
            background_appearance: Cell::new(WindowBackgroundAppearance::Opaque),
            touches: RefCell::new(Touches::default()),
            touch_keyboard: Default::default(),
            scale_factor: Cell::new(scale_factor),
            restore_from_minimized: Cell::new(restore_from_minimized),
            buffer_release: RefCell::default(),
            min_size: Cell::new(min_size),
            callbacks,
            frame_signal: Arc::new(PlatformFrameSignal::new()),
            pressed_key_names: RefCell::default(),
            frame_requested: Arc::new(AtomicBool::new(false)),
            ime_enabled: Cell::new(true),
            ime_composing: Cell::new(false),
            ime_cancelling: Cell::new(false),
            ime_focus: Cell::new(None),
            last_ime_caret: Cell::new(None),
            pending_surrogate: Cell::new(pending_surrogate),
            key_was_offered: Cell::new(false),
            client_button_keys: Cell::new(None),
            blocked_file_drag: Cell::new(false),
            accepted_content: Cell::default(),
            last_reported_modifiers: Cell::new(last_reported_modifiers),
            last_reported_capslock: Cell::new(last_reported_capslock),
            mouse_exit_sent: Cell::new(false),
            pen_left_at: Cell::new(None),
            hovered: Cell::new(hovered),
            nc_button_pressed: Cell::new(false),
            mouse_tracking: Cell::new(None),
            renderer: RefCell::new(renderer),
            force_render_pending: Cell::new(false),
            click_state,
            resizing_cursor: Cell::new(false),
            caption_button_press: Cell::new(caption_button_press),
            pending_capture_cancel: RefCell::default(),
            display: Cell::new(display),
            pending_dpi_change_frame: Cell::new(None),
            pending_show: Cell::new(None),
            zoom_on_show: Cell::new(false),
            pending_minimize: Cell::new(None),
            hwnd,
            direct_manipulation,
            a11y: A11yState::default(),
            mouse_position: Cell::new(Point::default()),
            input_region: RefCell::default(),
            added_layered_for_input_region: Cell::new(false),
            pending_external_drag: RefCell::new(None),
            is_dragging_text: Cell::new(false),
        })
    }

    #[inline]
    fn is_fullscreen(&self) -> bool {
        matches!(self.restore.get(), Some(Restore::Fullscreen { .. }))
    }

    fn is_maximized(&self) -> bool {
        !self.is_fullscreen() && unsafe { IsZoomed(self.hwnd) }.as_bool()
    }

    fn bounds(&self) -> Bounds<Pixels> {
        self.frame.get().to_pixels(self.scale_factor.get())
    }

    fn window_rect_for_frame(&self, frame: Bounds<DevicePixels>) -> RECT {
        self.border_offset
            .window_rect_for_frame(frame, visible_frame_thickness(self.hwnd).unwrap_or(1))
    }

    fn place_rect(&self, rect: RECT, flags: SET_WINDOW_POS_FLAGS) -> Result<()> {
        // SAFETY: This task runs on the owner thread of the live HWND.
        unsafe {
            SetWindowPos(
                self.hwnd,
                None,
                rect.left,
                rect.top,
                rect.right - rect.left,
                rect.bottom - rect.top,
                SWP_NOZORDER | SWP_NOACTIVATE | flags,
            )
        }
        .context("unable to set window bounds")
    }

    fn place_frame(&self, frame: Bounds<DevicePixels>, flags: SET_WINDOW_POS_FLAGS) {
        self.pending_dpi_change_frame.set(Some(frame));
        self.place_rect(self.window_rect_for_frame(frame), flags)
            .log_err();
        self.pending_dpi_change_frame.set(None);
    }

    /// Windows ignores `SetWindowPos` while a window is minimized, so set the
    /// position that the window returns to.
    fn place_minimized(&self, rect: RECT) -> Result<()> {
        // SAFETY: MonitorFromRect reads the rect only for the duration of the call.
        let monitor = unsafe { MonitorFromRect(&rect, MONITOR_DEFAULTTONEAREST) };
        let info = get_monitor_info(monitor)?.monitorInfo;
        let style = WINDOW_EX_STYLE(get_window_long(self.hwnd, GWL_EXSTYLE) as _);
        let mut placement = self.placement()?;
        placement.rcNormalPosition = WorkspaceOffset::new(style, &info).to_workspace(rect);
        placement.showCmd = SW_SHOWMINNOACTIVE.0 as u32;
        // SAFETY: The window is alive and `placement` outlives the call.
        unsafe { SetWindowPlacement(self.hwnd, &placement) }
            .context("unable to set the restored window bounds")
    }

    fn place_maximized(&self, monitor: HMONITOR) -> Result<()> {
        // Windows doesn't always adjust the maximized overhang after a DPI change.
        let work = get_monitor_info(monitor)?.monitorInfo.rcWork;
        let (border, _, _, _) = self.border_offset.sides();
        self.place_rect(
            screen_rect(rect_bounds(work).dilate(DevicePixels(border))),
            SWP_FRAMECHANGED,
        )
    }

    fn sync_geometry(&self) -> Option<Size<DevicePixels>> {
        // SAFETY: This window's HWND is live on the UI thread.
        if unsafe { IsIconic(self.hwnd) }.as_bool() {
            return None;
        }
        // WM_MOVE can precede WM_SIZE. Capture the last windowed frame before
        // either message replaces it, in case the native placement uses another DPI.
        self.update_restore_frame();
        if let Some(frame) = self.measure_frame().log_err() {
            self.frame.set(frame);
        }
        let mut client = RECT::default();
        // SAFETY: The HWND is live and client is a writable RECT.
        unsafe { GetClientRect(self.hwnd, &mut client) }.log_err()?;
        let size = size(DevicePixels(client.right), DevicePixels(client.bottom));
        self.client_size.set(size);
        self.renderer.borrow_mut().restore_window_buffers(size);
        Some(size)
    }

    /// Windows 10 reports a hidden window's whole window rect as its visible
    /// frame, so derive the frame from the window's style until it is shown.
    fn measure_frame(&self) -> Result<Bounds<DevicePixels>> {
        // SAFETY: The HWND is live on its UI thread.
        if unsafe { IsWindowVisible(self.hwnd) }.as_bool() {
            return visible_frame_rect(self.hwnd).map(rect_bounds);
        }
        let mut rect = RECT::default();
        // SAFETY: The HWND is live on its UI thread and rect is writable.
        unsafe { GetWindowRect(self.hwnd, &mut rect) }?;
        Ok(if self.is_fullscreen() {
            rect_bounds(rect)
        } else if self.is_maximized() {
            let (border, _, _, _) = self.border_offset.sides();
            rect_bounds(rect).dilate(DevicePixels(-border))
        } else {
            self.border_offset
                .frame_for_window_rect(rect, visible_frame_thickness(self.hwnd).unwrap_or(1))
        })
    }

    /// A frame-only change sends neither WM_MOVE nor WM_SIZE. Compare against
    /// what those messages already reported during the native placement.
    fn sync_after_placement(&self) {
        let reported = self.frame.get();
        self.sync_geometry();
        if self.frame.get() != reported {
            self.notify_moved();
        }
    }

    fn notify_moved(&self) {
        self.callbacks.moved.with(|callback| callback());
    }

    fn placement(&self) -> Result<WINDOWPLACEMENT> {
        let mut placement = WINDOWPLACEMENT {
            length: std::mem::size_of::<WINDOWPLACEMENT>() as u32,
            ..Default::default()
        };
        // SAFETY: The window is alive and placement has the required length.
        unsafe { GetWindowPlacement(self.hwnd, &mut placement) }
            .context("failed to get window placement")?;
        Ok(placement)
    }

    fn normal_placement(&self) -> Option<RestoreFrame> {
        let rect = self.placement().log_err()?.rcNormalPosition;
        let style = WINDOW_EX_STYLE(get_window_long(self.hwnd, GWL_EXSTYLE) as _);
        let monitors = available_monitors().into_iter().filter_map(|monitor| {
            Some((monitor, get_monitor_info(monitor).log_err()?.monitorInfo))
        });
        let (monitor, rect) =
            WorkspaceOffset::resolve(rect, style, self.display.get().handle, monitors, |screen| {
                // SAFETY: The translated rectangle is valid for this call.
                unsafe { MonitorFromRect(screen, MONITOR_DEFAULTTONEAREST) }
            })?;
        // Keep the frame measured on the restore monitor when this HWND's borders
        // have been recomputed for a different DPI.
        let capture_scale = get_scale_factor_for_monitor(monitor).log_err()?;
        if capture_scale != self.scale_factor.get() {
            return None;
        }
        Some(RestoreFrame {
            bounds: self
                .border_offset
                .frame_for_window_rect(rect, visible_frame_thickness(self.hwnd).unwrap_or(1)),
            monitor,
            capture_scale,
        })
    }

    fn restore_frame(&self) -> RestoreFrame {
        match self.restore.get() {
            // After a drag to the top of the screen maximizes the window, Windows
            // corrects the restore position without sending WM_MOVE or WM_SIZE.
            Some(Restore::Maximized(frame)) => self.normal_placement().unwrap_or(frame),
            Some(Restore::Fullscreen { frame, .. }) => frame,
            None => {
                let display = self.display.get();
                RestoreFrame {
                    bounds: self.frame.get(),
                    monitor: display.handle,
                    capture_scale: display.scale_factor(),
                }
            }
        }
    }

    fn update_restore_frame(&self) {
        if self.is_fullscreen() {
            return;
        }
        if self.is_maximized() {
            let frame = self
                .normal_placement()
                .unwrap_or_else(|| self.restore_frame());
            self.restore.set(Some(Restore::Maximized(frame)));
        } else if let Some(Restore::Maximized(restore)) = self.restore.take() {
            // WM_MOVE can precede WM_DPICHANGED and hasn't updated `display` yet.
            // SAFETY: This is the live HWND being restored on its owner thread.
            let monitor = unsafe { MonitorFromWindow(self.hwnd, MONITOR_DEFAULTTONULL) };
            if monitor == restore.monitor && restore.scale_factor() != self.scale_factor.get() {
                self.pending_dpi_change_frame.set(Some(restore.bounds));
            }
        }
    }

    fn window_bounds(&self) -> WindowBounds {
        match self.restore.get() {
            Some(Restore::Fullscreen { frame, .. }) => WindowBounds::Fullscreen(frame.logical()),
            Some(Restore::Maximized(_)) => WindowBounds::Maximized(self.restore_frame().logical()),
            None => WindowBounds::Windowed(self.bounds()),
        }
    }

    /// get the logical size of the app's drawable area.
    ///
    /// Currently, GPUI uses the logical size of the app to handle mouse interactions (such as
    /// whether the mouse collides with other elements of GPUI).
    fn content_size(&self) -> Size<Pixels> {
        self.client_size.get().to_pixels(self.scale_factor.get())
    }
}

impl WindowsWindowInner {
    pub(crate) fn apply_appearance(&self, appearance: WindowAppearance) {
        if self.state.appearance.replace(appearance) == appearance {
            return;
        }
        configure_dwm_dark_mode(self.hwnd, appearance, self.resources.windows_build_number);
        self.state
            .callbacks
            .appearance_changed
            .with(|callback| callback());
    }

    pub(crate) fn is_hovered(&self) -> bool {
        self.state.hovered.get()
    }

    #[cfg(test)]
    pub(crate) fn hold_accessibility_adapter(&self) -> impl Drop + '_ {
        let a11y = &self.state.a11y;
        let adapter = a11y.adapter.borrow_mut();
        gpui_util::defer(move || {
            drop(adapter);
            a11y.flush_pending_focus();
        })
    }

    pub(crate) fn apply_cursor(&self, cursor: Option<HCURSOR>) -> bool {
        // SAFETY: The window and the shared system cursor belong to the live UI thread.
        unsafe {
            if self.state.resizing_cursor.get() || !IsWindowEnabled(self.hwnd).as_bool() {
                return false;
            }
            SetCursor(cursor);
        }
        true
    }

    fn wake_vsync_if_shown(&self) {
        if !self.destroyed.get()
            && is_shown_and_not_minimized(self.hwnd)
            && let Some(platform) = self.resources.platform.upgrade()
        {
            platform.wake_vsync();
        }
    }

    /// Asks the vsync worker to invalidate the window at the next vsync. A
    /// window that can't be presented keeps the request until it can.
    fn request_vsync_frame(&self) {
        if !self.state.frame_requested.swap(true, Ordering::AcqRel) {
            self.wake_vsync_if_shown();
        }
    }

    fn unregister(&self) {
        self.state.pending_external_drag.take();
        self.resources.registry.remove(self.hwnd);
        self.state.buffer_release.take();
    }

    /// Whether the window is being presented: shown and not minimized, on a
    /// display that is on. Windows has no notification for a window fully
    /// covered by other windows, so that case reports `Visible`, but [`cover`]
    /// makes frames rare then.
    fn visibility(&self) -> WindowVisibility {
        if self.resources.registry.display_shows_windows() && is_window_presentable(self.hwnd) {
            WindowVisibility::Visible
        } else {
            WindowVisibility::Hidden
        }
    }

    fn new(context: &mut WindowCreateContext, hwnd: HWND) -> Result<Rc<Self>> {
        let state = WindowsWindowState::new(
            hwnd,
            &context.graphics,
            context.restore,
            context.display,
            context.min_size,
            context.appearance,
            context.border_offset.clone(),
        )?;
        let target = crate::wrapper::SafeHwnd::from(hwnd);
        let validation_number = context.resources.validation_number;
        state
            .renderer
            .borrow_mut()
            .on_effects_ready(Arc::new(move || {
                // SAFETY: the message carries only the number that tells it from other programs' messages. If the
                // window is gone, posting fails.
                unsafe {
                    PostMessageW(
                        Some(target.as_raw()),
                        WM_GPUI_FORCE_UPDATE_WINDOW,
                        WPARAM(validation_number),
                        LPARAM(0),
                    )
                }
                .ok();
            }));

        Ok(Rc::new(Self {
            hwnd,
            resources: context.resources.clone(),
            destroyed: Cell::new(false),
            dialog_owner: crate::dialog::DialogOwner::new(hwnd),
            state,
            handle: context.handle,
            hide_title_bar: context.hide_title_bar,
            is_movable: context.is_movable,
            is_resizable: context.is_resizable,
            is_minimizable: context.is_minimizable,
            system_settings: WindowsSystemSettings::new(),
            modal_owner: context.modal_owner,
        }))
    }

    /// Places the still-hidden window so its visible frame covers `frame`.
    ///
    /// DWM can only measure the border once the HWND exists. With a hidden
    /// title bar, `reserve_top` keeps the visible top border above the client
    /// area, as a system title bar would.
    fn place_requested_frame(&self, frame: Bounds<DevicePixels>, reserve_top: bool) -> Result<()> {
        let thickness = visible_frame_thickness(self.hwnd).unwrap_or(1);
        let previous_top = self.state.border_offset.top_offset.get();
        if reserve_top {
            self.state.border_offset.set_top(thickness);
        }
        if self.state.is_fullscreen() {
            return Ok(());
        }
        let mut rect = self
            .state
            .border_offset
            .window_rect_for_frame(frame, thickness);
        if self.is_resizable
            && !self.state.is_maximized()
            && let Some(minimum) = self.state.min_size.get()
        {
            let minimum = minimum.to_device_pixels(self.state.scale_factor.get());
            let border = &self.state.border_offset;
            rect.right = rect
                .right
                .max(rect.left + (minimum.width.0 + border.width_offset.get()));
            rect.bottom = rect
                .bottom
                .max(rect.top + (minimum.height.0 + border.height_offset.get()));
        }
        let mut placement = self.state.placement()?;
        let style = WINDOW_EX_STYLE(get_window_long(self.hwnd, GWL_EXSTYLE) as _);
        let info = get_monitor_info(self.state.display.get().handle)?;
        let rect = WorkspaceOffset::new(style, &info.monitorInfo).to_workspace(rect);
        if placement.rcNormalPosition != rect {
            placement.rcNormalPosition = rect;
            placement.showCmd = SW_HIDE.0 as u32;
            // SAFETY: This placement belongs to the still-hidden window being created.
            if let Err(error) = unsafe { SetWindowPlacement(self.hwnd, &placement) } {
                self.state.border_offset.set_top(previous_top);
                return Err(error.into());
            }
        }
        // The window rect can stay the same while the client area moves below a
        // reserved top border, so recompute the client area explicitly.
        if self.state.border_offset.top_offset.get() != previous_top {
            events::notify_frame_changed(self.hwnd);
        }
        Ok(())
    }

    fn request_window_drag(&self, hit: u32) {
        // SAFETY: Post only integer values. The modal move/resize loop must
        // start after GPUI has finished dispatching the current mouse press.
        unsafe {
            PostMessageW(
                Some(self.hwnd),
                WM_GPUI_START_WINDOW_DRAG,
                WPARAM(self.resources.validation_number),
                LPARAM(hit as isize),
            )
        }
        .log_err();
    }

    fn request_window_menu(&self, screen_position: LPARAM) {
        // TrackPopupMenu pumps messages. Start it outside the GPUI update that requested it.
        // SAFETY: The message carries only the window token and signed screen coordinates.
        unsafe {
            PostMessageW(
                Some(self.hwnd),
                WM_GPUI_SHOW_WINDOW_MENU,
                WPARAM(self.resources.validation_number),
                screen_position,
            )
        }
        .log_err();
    }

    fn toggle_maximize(&self) {
        let Some(window) = self.resources.registry.get(self.hwnd) else {
            return;
        };
        self.resources
            .executor
            .spawn(async move {
                if !window.is_registered() || window.state.is_fullscreen() {
                    return;
                }
                let command = if window.state.is_maximized() {
                    SW_NORMAL
                } else {
                    SW_MAXIMIZE
                };
                window.show_window(command);
            })
            .detach();
    }

    fn toggle_fullscreen(self: &Rc<Self>) {
        let this = self.clone();
        self.resources
            .executor
            .spawn(async move {
                if this.destroyed.get() {
                    return;
                }
                let style = WINDOW_STYLE(get_window_long(this.hwnd, GWL_STYLE) as _);
                let display = this.state.display.get();
                if let Some(Restore::Fullscreen {
                    style: windowed,
                    frame,
                }) = this.state.restore.get()
                {
                    this.state.restore.set(None);
                    let frame = frame.on_a_display(display);
                    set_non_rude_hwnd(this.hwnd, true);
                    let style = (style & !WINDOWED_STYLE) | windowed;
                    // SAFETY: This task runs on the owning thread of the live window.
                    unsafe { set_window_long(this.hwnd, GWL_STYLE, style.0 as isize) };
                    // DPI or settings changes in fullscreen can have measured a frameless style.
                    // SAFETY: The HWND now has its restored style on the owner thread.
                    let dpi = unsafe { GetDpiForWindow(this.hwnd) };
                    this.state
                        .border_offset
                        .update(this.hwnd, dpi, this.hide_title_bar)
                        .log_err();
                    if this.state.is_maximized() {
                        this.state.restore.set(Some(Restore::Maximized(frame)));
                        this.state.place_maximized(display.handle).log_err();
                    // SAFETY: This task runs on the owning thread of the live window.
                    } else if unsafe { IsIconic(this.hwnd) }.as_bool() {
                        let rect = this.state.window_rect_for_frame(frame.bounds);
                        this.state.place_minimized(rect).log_err();
                    } else {
                        this.state.place_frame(frame.bounds, SWP_FRAMECHANGED);
                    }
                } else {
                    let frame = this.state.restore_frame();
                    this.state.restore.set(Some(Restore::Fullscreen {
                        style: style & WINDOWED_STYLE,
                        frame,
                    }));
                    set_non_rude_hwnd(this.hwnd, false);
                    // SAFETY: This task runs on the owning thread of the live window.
                    unsafe {
                        set_window_long(this.hwnd, GWL_STYLE, (style & !FRAME_STYLE).0 as isize)
                    };
                    this.state
                        .place_rect(screen_rect(display.physical_bounds()), SWP_FRAMECHANGED)
                        .log_err();
                }
                this.state.sync_after_placement();
            })
            .detach();
    }

    fn is_registered(&self) -> bool {
        !self.destroyed.get()
            && self
                .resources
                .registry
                .get(self.hwnd)
                .is_some_and(|window| std::ptr::eq(window.as_ref(), self))
    }

    fn is_active(&self) -> bool {
        // SAFETY: GetActiveWindow only queries the calling UI thread.
        self.hwnd == unsafe { GetActiveWindow() }
    }

    fn is_popup(&self) -> bool {
        WINDOW_EX_STYLE(get_window_long(self.hwnd, GWL_EXSTYLE) as u32).contains(WS_EX_TOOLWINDOW)
    }

    fn can_activate(&self) -> bool {
        // SAFETY: Both queries inspect the registered HWND on the UI thread.
        self.is_registered()
            && unsafe {
                IsWindowVisible(self.hwnd).as_bool() && IsWindowEnabled(self.hwnd).as_bool()
            }
    }

    /// The window that gets the focus for this one: itself, or the dialog that blocks it.
    pub(crate) fn focus_target(&self) -> Option<HWND> {
        if self.can_activate() {
            return Some(self.hwnd);
        }
        // SAFETY: IsWindowVisible inspects the registered HWND on the UI thread.
        if !self.is_registered() || !unsafe { IsWindowVisible(self.hwnd) }.as_bool() {
            return None;
        }
        self.resources.registry.blocking_dialog(self.hwnd)
    }

    pub(crate) fn apply_click_through(&self, click_through: bool) {
        let current = WINDOW_EX_STYLE(get_window_long(self.hwnd, GWL_EXSTYLE) as u32);
        let mut desired = current;
        let mut configure_layered_alpha = false;
        if click_through {
            desired |= WS_EX_TRANSPARENT;
            if !current.contains(WS_EX_LAYERED) {
                desired |= WS_EX_LAYERED;
                self.state.added_layered_for_input_region.set(true);
                configure_layered_alpha = !current.contains(WS_EX_NOREDIRECTIONBITMAP);
            }
        } else {
            desired &= !WS_EX_TRANSPARENT;
            if self.state.added_layered_for_input_region.replace(false) {
                desired &= !WS_EX_LAYERED;
            }
        }
        if desired == current {
            return;
        }
        // SAFETY: `self.hwnd` is a live window owned by this UI thread.
        unsafe {
            set_window_long(self.hwnd, GWL_EXSTYLE, desired.0 as isize);
            if configure_layered_alpha {
                SetLayeredWindowAttributes(self.hwnd, COLORREF(0), u8::MAX, LWA_ALPHA).log_err();
            }
        }
        events::notify_frame_changed(self.hwnd);
    }

    pub(crate) fn activate(self: &Rc<Self>, activation: Activation) {
        let this = self.clone();
        self.resources
            .executor
            .spawn(async move {
                match activation {
                    Activation::Window => this.show_initially(),
                    Activation::Application => {}
                }
                if this.focus_target().is_none() {
                    return;
                }
                // SAFETY: The window is registered on this UI thread. Restoring can
                // re-enter window procedures, so look for the target again before
                // requesting focus.
                unsafe {
                    if IsIconic(this.hwnd).as_bool() {
                        this.show_window(SW_RESTORE);
                    }
                    // The user can minimize a dialog of the app, too.
                    let registry = &this.resources.registry;
                    if let Some(dialog) = this.focus_target().and_then(|hwnd| registry.get(hwnd))
                        && IsIconic(dialog.hwnd).as_bool()
                    {
                        dialog.show_window(SW_RESTORE);
                    }
                    if let Some(target) = this.focus_target() {
                        request_foreground(target);
                    }
                }
            })
            .detach();
    }

    fn show_initially(&self) {
        if !self.is_registered() {
            return;
        }
        let Some(mut show) = self.state.pending_show.take() else {
            return;
        };
        if self.state.zoom_on_show.take() {
            show = if show == SW_SHOWMINNOACTIVE || !self.state.is_maximized() {
                SW_SHOWMAXIMIZED
            } else if show == SW_SHOWNA {
                SW_SHOWNOACTIVATE
            } else {
                SW_NORMAL
            };
        }
        self.state.callbacks.request_frame.with(|request_frame| {
            request_frame(RequestFrameOptions {
                require_presentation: true,
                ..Default::default()
            });
            self.redraw_held_frame(request_frame);
        });
        if !self.is_registered() {
            return;
        }
        self.show_window(show);
    }

    /// Draws again at once if the frame wasn't presented, so that the window doesn't miss a frame.
    fn redraw_held_frame(&self, request_frame: &mut dyn FnMut(RequestFrameOptions)) {
        if self.state.renderer.borrow().holds_frame() && self.state.force_render_pending.take() {
            request_frame(RequestFrameOptions {
                require_presentation: true,
                force_render: true,
                ..Default::default()
            });
        }
    }

    fn show_window(&self, show: SHOW_WINDOW_CMD) {
        // SAFETY: The caller checked that this window is registered on its UI thread.
        unsafe {
            let _ = ShowWindow(self.hwnd, show);
        }
        if self.is_registered() {
            self.state.sync_after_placement();
        }
    }

    fn system_settings(&self) -> &WindowsSystemSettings {
        &self.system_settings
    }
}

struct WindowCreateContext {
    inner: Option<Result<Rc<WindowsWindowInner>>>,
    handle: AnyWindowHandle,
    hide_title_bar: bool,
    display: WindowsDisplay,
    is_movable: bool,
    is_resizable: bool,
    is_minimizable: bool,
    min_size: Option<Size<Pixels>>,
    resources: Rc<WindowResources>,
    appearance: WindowAppearance,
    graphics: WindowGraphics,
    modal_owner: Option<HWND>,
    border_offset: WindowBorderOffset,
    restore: Option<Restore>,
}

impl WindowResources {
    pub(crate) fn open(
        self: &Rc<Self>,
        handle: AnyWindowHandle,
        params: WindowParams,
        graphics: WindowGraphics,
    ) -> Result<Box<dyn PlatformWindow>> {
        let this = self.create_window(handle, &params, graphics)?;
        self.registry.register(&this)?;
        this.wake_vsync_if_shown();

        let show = if params.show && !params.focus {
            // Keeps the state the window was created in, while
            // `SW_SHOWNOACTIVATE` would restore a maximized window.
            SW_SHOWNA
        } else if this.state.is_maximized() {
            // For a process's first `SW_SHOW`, Windows uses the launcher's show
            // command instead. Explorer passes `SW_SHOWNORMAL`, which would
            // restore the window.
            SW_SHOWMAXIMIZED
        } else {
            SW_SHOW
        };
        this.state.pending_show.set(Some(show));

        if params.show {
            // Presenting the first frame and `ShowWindow` both need `App` to be
            // free, so show the window once the caller has returned.
            let window = this.clone();
            self.executor
                .spawn(async move { window.show_initially() })
                .detach();
        }

        Ok(Box::new(WindowsWindow { inner: this }))
    }

    fn create_window(
        self: &Rc<Self>,
        handle: AnyWindowHandle,
        params: &WindowParams,
        graphics: WindowGraphics,
    ) -> Result<Rc<WindowsWindowInner>> {
        let windows_build_number = self.windows_build_number;
        #[cfg(test)]
        anyhow::ensure!(
            !params.show || !matches!(graphics, WindowGraphics::Unrendered),
            "unrendered test windows must stay hidden"
        );
        register_window_class(self.icon);
        let owner = match params.kind {
            WindowKind::Normal | WindowKind::PopUp => None,
            WindowKind::AnchoredPopup(_) => return Err(popup::PopupNotSupportedError.into()),
            WindowKind::Floating => {
                // SAFETY: GetActiveWindow only queries the calling UI thread.
                self.registry
                    .get(unsafe { GetActiveWindow() })
                    .filter(|window| window.can_activate() && !window.is_popup())
                    .map(|window| window.hwnd)
            }
            WindowKind::Dialog => self.registry.dialog_owner().map(|window| window.hwnd),
        };
        let hide_title_bar = params
            .titlebar
            .as_ref()
            .map(|titlebar| titlebar.appears_transparent)
            .unwrap_or(true);
        let window_name = null_terminated(
            params
                .titlebar
                .as_ref()
                .and_then(|titlebar| titlebar.title.as_ref())
                .map(|title| title.as_ref())
                .unwrap_or(""),
        );

        let (mut dwexstyle, dwstyle) = if params.kind == WindowKind::PopUp {
            // Windows limits windows without `WS_POPUP` to the size of all monitors.
            (WS_EX_TOOLWINDOW | WS_EX_TOPMOST, WS_POPUP)
        } else {
            let mut dwstyle = WS_SYSMENU;

            if params.is_resizable {
                dwstyle |= WS_THICKFRAME | WS_MAXIMIZEBOX;
            }

            if params.is_minimizable {
                dwstyle |= WS_MINIMIZEBOX;
            }
            let dwexstyle = if params.kind == WindowKind::Dialog {
                dwstyle |= WS_POPUP | WS_CAPTION;
                WS_EX_DLGMODALFRAME
            } else if owner.is_some() {
                dwstyle |= WS_POPUP;
                WINDOW_EX_STYLE::default()
            } else {
                WS_EX_APPWINDOW
            };

            (dwexstyle, dwstyle)
        };
        let dwstyle = dwstyle | WS_CAPTION | WS_CLIPSIBLINGS;
        dwexstyle |= WS_EX_WINDOWEDGE;
        if graphics.uses_direct_composition() {
            dwexstyle |= WS_EX_NOREDIRECTIONBITMAP;
        }

        let hinstance = get_module_handle();
        let appearance = self
            .platform
            .upgrade()
            .context("platform closed")?
            .window_appearance();
        let named = params.display_id.and_then(WindowsDisplay::new);
        let primary = WindowsDisplay::primary_monitor()
            .or(named)
            .context("failed to find any monitor")?;
        let (target, display, requested_frame) =
            restore_bounds(named, primary, params.window_bounds);
        let requested_frame = match params.kind {
            WindowKind::PopUp | WindowKind::AnchoredPopup(_) => requested_frame,
            WindowKind::Normal | WindowKind::Floating | WindowKind::Dialog => {
                keep_title_bar_on_screen(requested_frame, display)
            }
        };
        let border_offset =
            WindowBorderOffset::new(dwstyle, dwexstyle, display.dpi(), hide_title_bar)?;
        // The visible border can only be measured once the HWND exists, so start
        // from the usual 1px and correct the placement after creation.
        let window_rect = border_offset.window_rect_for_frame(requested_frame, 1);
        let fullscreen = matches!(params.window_bounds, WindowBounds::Fullscreen(_));
        let frame = RestoreFrame {
            bounds: requested_frame,
            monitor: display.handle,
            capture_scale: display.scale_factor(),
        };
        let (style, rect, restore) = match params.window_bounds {
            WindowBounds::Windowed(_) => (dwstyle, window_rect, None),
            WindowBounds::Maximized(_) => (
                dwstyle | WS_MAXIMIZE,
                window_rect,
                Some(Restore::Maximized(frame)),
            ),
            // `WS_POPUP` keeps Windows from adding `WS_CAPTION`.
            WindowBounds::Fullscreen(_) => (
                (dwstyle & !FRAME_STYLE) | WS_POPUP,
                screen_rect(target.physical_bounds()),
                Some(Restore::Fullscreen {
                    style: dwstyle & WINDOWED_STYLE,
                    frame,
                }),
            ),
        };
        let modal_owner = owner.filter(|_| params.kind == WindowKind::Dialog);
        let mut context = WindowCreateContext {
            inner: None,
            handle,
            hide_title_bar,
            display: if fullscreen { target } else { display },
            is_movable: params.is_movable,
            is_resizable: params.is_resizable,
            is_minimizable: params.is_minimizable,
            min_size: params.window_min_size,
            resources: self.clone(),
            appearance,
            graphics,
            modal_owner,
            border_offset,
            restore,
        };
        let creation_result = unsafe {
            CreateWindowExW(
                dwexstyle,
                WINDOW_CLASS_NAME,
                &window_name,
                style,
                rect.left,
                rect.top,
                rect.right - rect.left,
                rect.bottom - rect.top,
                owner,
                None,
                Some(hinstance.into()),
                Some(&context as *const _ as *const _),
            )
        };

        // Failure to create a `WindowsWindowState` can cause window creation to fail,
        // so check the inner result first.
        let this = context.inner.take().transpose()?;
        let hwnd = creation_result?;
        let this = this.unwrap();

        register_drag_drop(&this)?;
        // Only WM_DESTROY enables the owner again, so wait until creation can't fail.
        if let Some(owner) = modal_owner {
            // SAFETY: Only a modal dialog disables its owner until WM_DESTROY.
            unsafe {
                let _ = EnableWindow(owner, false);
            }
        }
        set_non_rude_hwnd(hwnd, !fullscreen);
        configure_dwm_dark_mode(hwnd, appearance, windows_build_number);
        let is_popup = params.kind == WindowKind::PopUp;
        if is_popup {
            hide_dwm_border(hwnd, windows_build_number);
        }
        this.place_requested_frame(
            requested_frame,
            !is_popup && hide_title_bar && windows_build_number >= 22000,
        )
        .log_err();
        if this.state.is_maximized() && target.handle != display.handle {
            this.state.update_restore_frame();
            this.state.place_maximized(target.handle).log_err();
        }
        if let Some(size) = this.state.sync_geometry() {
            this.state.renderer.borrow_mut().resize(size);
        }
        Ok(this)
    }
}

impl rwh::HasWindowHandle for WindowsWindow {
    fn window_handle(&self) -> std::result::Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let raw = rwh::Win32WindowHandle::new(unsafe {
            NonZeroIsize::new_unchecked(self.inner.hwnd.0 as isize)
        })
        .into();
        Ok(unsafe { rwh::WindowHandle::borrow_raw(raw) })
    }
}

impl rwh::HasDisplayHandle for WindowsWindow {
    fn display_handle(&self) -> std::result::Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        Ok(rwh::DisplayHandle::windows())
    }
}

impl Drop for WindowsWindow {
    fn drop(&mut self) {
        if self.inner.destroyed.get() {
            return;
        }
        self.inner.unregister();
        // Hiding the HWND can report deactivation, visibility changes and a
        // leaving pointer after the GPUI window is gone.
        self.inner.state.callbacks.hover_status_change.clear();
        self.inner.state.callbacks.input.clear();
        self.inner.state.callbacks.active_status_change.clear();
        self.inner.state.callbacks.visibility_change.clear();
        self.inner.state.callbacks.request_frame.clear();
        self.inner.dialog_owner.close();
        if let Some(owner) = self.inner.modal_owner
            && !self.inner.resources.registry.has_modal_dialog(owner)
        {
            // SAFETY: The dialog is destroyed before its native owner.
            unsafe {
                let _ = EnableWindow(owner, true);
            }
        }
        unsafe { ShowWindowAsync(self.inner.hwnd, SW_HIDE).ok().log_err() };
        let this = self.inner.clone();
        let destruction = self.inner.resources.executor.spawn(async move {
            this.dialog_owner.when_idle().await;
            if this.destroyed.get() {
                return;
            }
            // SAFETY: the owner thread still has a live HWND and no dialog is using it.
            unsafe {
                DestroyWindow(this.hwnd).log_err();
            }
        });
        if let Some(platform) = self.inner.resources.platform.upgrade() {
            platform.track_window_destruction(destruction);
        } else {
            destruction.detach();
        }
    }
}

impl PlatformWindow for WindowsWindow {
    fn debug_state(&self) -> serde_json::Value {
        let state = &self.state;
        let restore = state.restore.get().map(|restore| {
            let (mode, frame) = match restore {
                Restore::Maximized(frame) => ("maximized", frame),
                Restore::Fullscreen { frame, style: _ } => ("fullscreen", frame),
            };
            serde_json::json!({
                "mode": mode,
                "frame": frame.bounds,
                "capture_scale": frame.capture_scale,
            })
        });
        let display = state.display.get();
        let cached = serde_json::json!({
            "frame": state.frame.get(),
            "client_size": state.client_size.get(),
            "scale_factor": state.scale_factor.get(),
            "monitor_bounds": display.physical_bounds(),
            "restore": restore,
            "frame_requested": state.frame_requested.load(Ordering::Relaxed),
            "force_render_pending": state.force_render_pending.get(),
        });
        let hwnd = self.hwnd;
        let native = (!self.destroyed.get()).then(|| {
            let placement = state.placement().ok().map(|placement| {
                serde_json::json!({
                    "show_cmd": placement.showCmd,
                    "flags": placement.flags.0,
                    "normal_position": rect_bounds(placement.rcNormalPosition),
                })
            });
            let mut client = RECT::default();
            // SAFETY: These queries run on the HWND's owner thread. The client
            // rectangle is writable and no handles escape the snapshot.
            let (dpi, monitor, client_size) = unsafe {
                let dpi = NonZeroU32::new(GetDpiForWindow(hwnd));
                let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL);
                let client_size = GetClientRect(hwnd, &mut client)
                    .ok()
                    .map(|()| rect_bounds(client).size);
                (dpi, monitor, client_size)
            };
            let monitor = (!monitor.is_invalid()).then_some(monitor);
            // SAFETY: These queries only compare or inspect the live window handle.
            let (active, visible, minimized, maximized) = unsafe {
                (
                    GetActiveWindow() == hwnd,
                    IsWindowVisible(hwnd).as_bool(),
                    IsIconic(hwnd).as_bool(),
                    IsZoomed(hwnd).as_bool(),
                )
            };
            serde_json::json!({
                "frame": state.measure_frame().ok(),
                "client_size": client_size,
                "dpi": dpi,
                "scale_factor": dpi.map(|dpi| dpi.get() as f32 / USER_DEFAULT_SCREEN_DPI as f32),
                "monitor_matches_cache": monitor.map(|monitor| monitor == display.handle),
                "monitor_bounds": monitor.and_then(|monitor| get_monitor_info(monitor).ok())
                    .map(|info| rect_bounds(info.monitorInfo.rcMonitor)),
                "active": active,
                "visible": visible,
                "minimized": minimized,
                "maximized": maximized,
                "cloaked": window_cloaked(hwnd),
                "placement": placement,
            })
        });
        serde_json::json!({
            "destroyed": self.destroyed.get(),
            "geometry_units": "device_pixels",
            "cached": cached,
            "native": native,
        })
    }

    fn bounds(&self) -> Bounds<Pixels> {
        self.state.bounds()
    }

    fn is_maximized(&self) -> bool {
        self.state.is_maximized()
    }

    fn window_bounds(&self) -> WindowBounds {
        self.state.window_bounds()
    }

    /// get the logical size of the app's drawable area.
    ///
    /// Currently, GPUI uses the logical size of the app to handle mouse interactions (such as
    /// whether the mouse collides with other elements of GPUI).
    fn content_size(&self) -> Size<Pixels> {
        self.state.content_size()
    }

    fn resize(&mut self, size: Size<Pixels>) {
        let this = self.inner.clone();

        self.inner
            .resources
            .executor
            .spawn(async move {
                if this.destroyed.get() || this.state.is_fullscreen() || this.state.is_maximized() {
                    return;
                }
                let size = size.to_device_pixels(this.state.scale_factor.get());
                let (left, top, right, bottom) = this.state.border_offset.sides();
                // SAFETY: The window is alive on its owner thread.
                if unsafe { IsIconic(this.hwnd) }.as_bool() {
                    // A window that was maximized before is maximized again.
                    if this.state.restore.get().is_none() {
                        let mut rect = this.state.window_rect_for_frame(this.state.frame.get());
                        rect.right = rect.left + size.width.0 + left + right;
                        rect.bottom = rect.top + size.height.0 + top + bottom;
                        this.state.place_minimized(rect).log_err();
                    }
                    return;
                }
                // SAFETY: The window is still alive and this task runs on its UI thread.
                unsafe {
                    SetWindowPos(
                        this.hwnd,
                        None,
                        0,
                        0,
                        size.width.0 + left + right,
                        size.height.0 + top + bottom,
                        SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
                    )
                    .context("unable to set window content size")
                    .log_err();
                }
                this.state.sync_after_placement();
            })
            .detach();
    }

    fn set_bounds(&mut self, bounds: Bounds<Pixels>, display_id: Option<DisplayId>) {
        let this = self.inner.clone();
        self.inner
            .resources
            .executor
            .spawn(async move {
                if this.destroyed.get() || this.state.is_fullscreen() || this.state.is_maximized() {
                    return;
                }
                // SAFETY: `this.hwnd` is still live (checked above) and this task runs on the UI thread.
                if unsafe { IsIconic(this.hwnd) }.as_bool() {
                    return;
                }
                let scale_factor = match display_id {
                    Some(display_id) => {
                        let Some(display) = WindowsDisplay::new(display_id) else {
                            return;
                        };
                        display.scale_factor()
                    }
                    None => this.state.scale_factor.get(),
                };
                let frame = bounds.to_device_pixels(scale_factor);
                this.state
                    .place_frame(frame, SET_WINDOW_POS_FLAGS::default());
                this.reconcile_display(this.hwnd);
                this.state.sync_after_placement();
            })
            .detach();
    }

    fn set_min_size(&mut self, size: Option<Size<Pixels>>) {
        self.state.min_size.set(size);
    }

    fn scale_factor(&self) -> f32 {
        self.state.scale_factor.get()
    }

    fn appearance(&self) -> WindowAppearance {
        self.state.appearance.get()
    }

    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        Some(Rc::new(self.state.display.get()))
    }

    fn mouse_position(&self) -> Point<Pixels> {
        let scale_factor = self.scale_factor();
        let point = unsafe {
            let mut point: POINT = std::mem::zeroed();
            GetCursorPos(&mut point)
                .context("unable to get cursor position")
                .log_err();
            ScreenToClient(self.inner.hwnd, &mut point).ok().log_err();
            point
        };
        logical_point(point.x as f32, point.y as f32, scale_factor)
    }

    fn modifiers(&self) -> Modifiers {
        current_modifiers()
    }

    fn capslock(&self) -> Capslock {
        current_capslock()
    }

    fn text_input_state_changed(&self, change: gpui::TextInputStateChange) {
        if matches!(change, gpui::TextInputStateChange::FocusLost) {
            self.inner.state.last_ime_caret.set(None);
            self.inner.cancel_ime_composition(self.inner.hwnd);
        }
        self.inner.touch_keyboard_follows_focus(change);
    }

    fn insets(&self) -> WindowInsets {
        self.inner.touch_keyboard_insets()
    }

    fn show_soft_keyboard(&self) {
        self.inner.request_touch_keyboard(true);
    }

    fn hide_soft_keyboard(&self) {
        self.inner.request_touch_keyboard(false);
    }

    fn prompt(
        &self,
        level: PromptLevel,
        msg: &str,
        detail: Option<&str>,
        answers: &[PromptButton],
    ) -> Option<Receiver<usize>> {
        Some(self.inner.dialog_owner.prompt(
            &self.inner.resources.executor,
            level,
            msg,
            detail,
            answers,
        ))
    }

    fn activate(&self) {
        self.inner.activate(Activation::Window);
    }

    fn request_attention(&self) {
        if self.is_active() {
            return;
        }

        let this = Rc::downgrade(&self.inner);
        self.inner
            .resources
            .executor
            .spawn(async move {
                let Some(this) = this.upgrade() else {
                    return;
                };
                // SAFETY: `GetActiveWindow` queries the calling thread's active window with no pointers.
                if !this.is_registered() || this.hwnd == unsafe { GetActiveWindow() } {
                    return;
                }
                let info = FLASHWINFO {
                    cbSize: std::mem::size_of::<FLASHWINFO>() as u32,
                    hwnd: this.hwnd,
                    dwFlags: FLASHW_ALL,
                    uCount: 1,
                    dwTimeout: 0,
                };
                // SAFETY: `this` is registered on this UI thread and `info` lives for the call.
                let _ = unsafe { FlashWindowEx(&info) };
            })
            .detach();
    }

    fn is_active(&self) -> bool {
        self.inner.is_active()
    }

    fn visibility(&self) -> WindowVisibility {
        self.inner.visibility()
    }

    fn is_hovered(&self) -> bool {
        self.inner.is_hovered()
    }

    fn background_appearance(&self) -> WindowBackgroundAppearance {
        self.state.background_appearance.get()
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        true
    }

    fn get_title(&self) -> String {
        // SAFETY: This window owns a live HWND on the calling thread.
        let length = unsafe { GetWindowTextLengthW(self.inner.hwnd) };
        if length == 0 {
            return String::new();
        }
        let mut title = vec![0; length as usize + 1];
        // SAFETY: The slice includes space for the terminator. Windows writes
        // at most the slice length and does not retain the buffer.
        let written = unsafe { GetWindowTextW(self.inner.hwnd, &mut title) };
        String::from_utf16_lossy(&title[..written as usize])
    }

    fn set_title(&mut self, title: &str) {
        unsafe { SetWindowTextW(self.inner.hwnd, &null_terminated(title)) }
            .inspect_err(|e| log::error!("Set title failed: {e}"))
            .ok();
    }

    fn set_background_appearance(&self, next: WindowBackgroundAppearance) {
        apply_background_appearance(
            self.inner.hwnd,
            self.inner.resources.windows_build_number,
            &self.state.background_appearance,
            next,
        )
        .log_err();
    }

    fn minimize(&self) {
        if self.state.pending_show.get().is_some() {
            self.state.zoom_on_show.set(false);
            self.state.pending_show.set(Some(SW_SHOWMINNOACTIVE));
            return;
        }
        let window = Rc::downgrade(&self.inner);
        let minimize = self.resources.executor.spawn(async move {
            if let Some(window) = window.upgrade()
                && window.is_registered()
            {
                window.state.pending_minimize.set(None);
                let hwnd = window.hwnd;
                // SAFETY: The registered window owns this HWND on the UI thread.
                unsafe { ShowWindowAsync(hwnd, SW_MINIMIZE).ok().log_err() };
            }
        });
        self.state.pending_minimize.set(Some(minimize));
    }

    fn titlebar_double_click(&self, is_resizable: bool, _is_minimizable: bool) {
        if is_resizable {
            self.zoom();
        }
    }

    fn zoom(&self) {
        if !self.is_resizable {
            return;
        }
        // A window maximized while fullscreen stays maximized after leaving fullscreen.
        if self.state.is_fullscreen() {
            return;
        }
        // SAFETY: The window is live and belongs to this UI thread.
        if unsafe { IsWindowVisible(self.inner.hwnd) }.as_bool() {
            self.inner.toggle_maximize();
            // Keep a pending minimize last. Windows can otherwise deliver it
            // between two zooms and the second zoom would reopen the window.
            if self.state.pending_minimize.take().is_some() {
                self.minimize();
            }
        } else if self.state.pending_show.get().is_some() {
            // Changing the zoom would show the window. Keep its original show
            // command so a second toggle can cancel the first.
            self.state.zoom_on_show.set(!self.state.zoom_on_show.get());
        }
    }

    fn toggle_fullscreen(&self) {
        self.inner.toggle_fullscreen();
    }

    fn is_fullscreen(&self) -> bool {
        self.state.is_fullscreen()
    }

    fn set_input_region(&self, region: Option<&[Bounds<Pixels>]>) {
        if self.destroyed.get() {
            return;
        }
        let region = InputRegion::from_bounds(region);
        let click_through = region.is_empty();
        *self.state.input_region.borrow_mut() = region;
        self.inner.apply_click_through(click_through);
    }

    fn callbacks(&self) -> Rc<WindowCallbacks> {
        self.state.callbacks.clone()
    }

    fn draw_if_changed(&self, scene: &Scene) -> gpui::DrawOutcome {
        let shown = self
            .state
            .renderer
            .borrow()
            .shows(scene, self.state.background_appearance.get());
        if shown {
            return gpui::DrawOutcome::Unchanged;
        }
        self.draw(scene)
    }

    fn draw(&self, scene: &Scene) -> gpui::DrawOutcome {
        self.state
            .renderer
            .borrow_mut()
            .draw(scene, self.state.background_appearance.get())
            .log_err();
        if self.state.renderer.borrow().holds_frame() {
            // GPUI may have drawn on its own, so leave the redraw to the next frame at the latest.
            self.state.force_render_pending.set(true);
        }
        // As with the display link on macOS, the window goes idle only after a
        // frame that neither presents nor asks for another. This keeps the
        // presentation GPUI sustains after high-rate input going.
        self.request_vsync_frame();
        if self.state.renderer.borrow().defers_frame() {
            return gpui::DrawOutcome::Deferred;
        }
        gpui::DrawOutcome::Presented
    }

    fn schedule_frame(&self) {
        self.request_vsync_frame();
    }

    fn frame_waker(&self) -> Option<Rc<dyn Fn()>> {
        let window = Rc::downgrade(&self.inner);
        Some(Rc::new(move || {
            if let Some(window) = window.upgrade() {
                window.request_vsync_frame();
            }
        }))
    }

    #[cfg(feature = "test-support")]
    fn render_to_image(&self, scene: &Scene) -> anyhow::Result<gpui::BgraImage> {
        self.state
            .renderer
            .borrow_mut()
            .render_to_image(scene, self.state.background_appearance.get())
    }

    fn sprite_atlas(&self) -> Rc<dyn PlatformAtlas> {
        self.state.renderer.borrow().sprite_atlas()
    }

    fn get_raw_handle(&self) -> HWND {
        self.inner.hwnd
    }

    fn supports_backdrop_effects(&self) -> bool {
        self.state.renderer.borrow().supports_backdrop_effects()
    }

    fn prepare_effect_shader(&self, shader: EffectShader, entry_points: EffectEntryPoints) {
        self.state
            .renderer
            .borrow()
            .prepare_effect_shader(shader, entry_points);
    }

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.state.renderer.borrow().gpu_specs()
    }

    fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        let caret = ime_caret_rect(bounds, self.state.scale_factor.get());
        self.inner.update_ime_position(self.inner.hwnd, caret);
    }

    fn show_window_menu(&self, position: Point<Pixels>) {
        let position = position.scale(self.scale_factor());
        let mut screen = POINT {
            x: position.x.as_f32().round() as i32,
            y: position.y.as_f32().round() as i32,
        };
        // SAFETY: The window is alive and screen is a writable client point.
        if unsafe { ClientToScreen(self.hwnd, &mut screen) }.as_bool() {
            let packed = (screen.y as u32) << 16 | screen.x as u16 as u32;
            self.request_window_menu(LPARAM(packed as isize));
        }
    }

    fn window_controls(&self) -> WindowControls {
        WindowControls {
            maximize: self.is_resizable,
            minimize: self.is_minimizable,
            ..Default::default()
        }
    }

    fn start_window_move(&self) {
        if self.is_movable {
            self.request_window_drag(HTCAPTION);
        }
    }

    fn start_window_resize(&self, edge: ResizeEdge) {
        if !self.is_resizable || self.state.is_maximized() {
            return;
        }
        self.request_window_drag(match edge {
            ResizeEdge::Top => HTTOP,
            ResizeEdge::TopRight => HTTOPRIGHT,
            ResizeEdge::Right => HTRIGHT,
            ResizeEdge::BottomRight => HTBOTTOMRIGHT,
            ResizeEdge::Bottom => HTBOTTOM,
            ResizeEdge::BottomLeft => HTBOTTOMLEFT,
            ResizeEdge::Left => HTLEFT,
            ResizeEdge::TopLeft => HTTOPLEFT,
        });
    }

    fn accept_external_content(&self, kinds: ExternalContentKinds) {
        self.inner.state.accepted_content.set(kinds);
    }

    fn can_start_external_drag(&self) -> bool {
        true
    }

    fn start_external_drag(&self, payload: &ExternalDragPayload) -> bool {
        // Encode the payload now so one with nothing draggable declines the drag
        // instead of handing GPUI's drag to an OS drag that never starts.
        let formats = match drag_formats(payload) {
            Ok(formats) => formats,
            Err(error) => {
                log::warn!("start_external_drag declined: {error:#}");
                return false;
            }
        };
        let picture = payload.picture().cloned();
        self.state
            .pending_external_drag
            .replace(Some(PendingDrag { formats, picture }));
        // SAFETY: `self.hwnd` is this window's handle, and the message carries no pointers.
        let posted = unsafe {
            PostMessageW(
                Some(self.hwnd),
                WM_GPUI_START_EXTERNAL_DRAG,
                WPARAM(self.resources.validation_number),
                LPARAM(0),
            )
        }
        .log_err()
        .is_some();
        if !posted {
            self.state.pending_external_drag.take();
        }
        posted
    }

    fn play_system_bell(&self) {
        // MB_OK: The sound specified as the Windows Default Beep sound.
        let _ = unsafe { MessageBeep(MB_OK) };
    }

    fn a11y_init(&self, callbacks: gpui::A11yCallbacks) {
        let (activation_handler, action_handler, _) = callbacks.into_handlers();
        let is_focused = unsafe { GetForegroundWindow() } == self.inner.hwnd;

        let adapter = accesskit_windows::Adapter::new(
            accesskit_windows::HWND(self.inner.hwnd.0),
            is_focused,
            action_handler,
        );

        *self.state.a11y.adapter.borrow_mut() = Some(A11yAdapter {
            adapter,
            activation_handler,
        });
    }

    fn a11y_tree_update(&self, tree_update: accesskit::TreeUpdate) {
        let events = self
            .state
            .a11y
            .with_adapter(|a11y| a11y.adapter.update_if_active(|| tree_update));
        // Release the adapter before raising events, because
        // `events.raise()` calls `UiaRaiseAutomationPropertyChangedEvent`
        // which may send a nested `WM_GETOBJECT` back into this window
        // procedure, re-entering `handle_wm_getobject` which also needs the adapter.
        if let Some(events) = events {
            events.raise();
        }
    }

    fn a11y_update_window_bounds(&self) {
        // Windows UIA handles window bounds tracking automatically.
    }
}

#[derive(Default)]
struct A11yState {
    adapter: RefCell<Option<A11yAdapter>>,
    pending_focus: Cell<Option<bool>>,
    provider_returned: Cell<bool>,
}

impl A11yState {
    fn is_busy(&self) -> bool {
        self.adapter.try_borrow_mut().is_err()
    }

    fn with_adapter<T>(&self, f: impl FnOnce(&mut A11yAdapter) -> Option<T>) -> Option<T> {
        let result = self.adapter.borrow_mut().as_mut().and_then(f);
        self.flush_pending_focus();
        result
    }

    fn flush_pending_focus(&self) {
        if let Some(focused) = self.pending_focus.take() {
            self.update_window_focus(focused);
        }
    }

    fn update_window_focus(&self, focused: bool) {
        // A nested message loop can run the activation task while AccessKit is still
        // building the tree. The outer borrow will apply the latest focus on return.
        let Ok(mut adapter) = self.adapter.try_borrow_mut() else {
            self.pending_focus.set(Some(focused));
            return;
        };
        let events = adapter
            .as_mut()
            .and_then(|a11y| a11y.adapter.update_window_focus_state(focused));
        drop(adapter);
        if let Some(events) = events {
            events.raise();
        }
    }
}

struct A11yAdapter {
    adapter: accesskit_windows::Adapter,
    activation_handler: A11yActivationHandler,
}

/// How often files that arrive during another drag check whether it is over.
const LATE_FILES_INTERVAL: Duration = Duration::from_millis(100);

#[implement(IDropTarget)]
struct WindowsDragDropHandler(
    Rc<WindowsWindowInner>,
    /// The answer to the drag over the window: `DROPEFFECT_NONE` unless the source offers something for copying.
    Rc<Cell<DROPEFFECT>>,
    /// What to read after a drop, unless the source offers files on disk.
    Cell<Option<Dropped>>,
);

impl WindowsDragDropHandler {
    fn new(window: Rc<WindowsWindowInner>) -> Self {
        Self(window, Rc::new(Cell::new(DROPEFFECT_NONE)), Cell::default())
    }

    fn handle_drag_drop(&self, input: PlatformInput) {
        self.0.state.callbacks.dispatch_input(input);
    }

    fn enabled(&self) -> bool {
        is_enabled(&self.0)
    }
}

fn is_enabled(window: &WindowsWindowInner) -> bool {
    // SAFETY: Only query the registered window, which a dialog can disable.
    unsafe { IsWindowEnabled(window.hwnd).as_bool() }
}

impl WindowsDragDropHandler_Impl {
    fn drag_is_blocked(&self) -> windows::core::Result<bool> {
        // A dialog can open after DragEnter. Cancel once, even if the owner
        // is enabled again before Drop arrives.
        if !self.0.state.blocked_file_drag.get() && !self.enabled() {
            self.DragLeave()?;
            self.0.state.blocked_file_drag.set(true);
        }
        Ok(self.0.state.blocked_file_drag.get())
    }
}

#[allow(non_snake_case)]
impl IDropTarget_Impl for WindowsDragDropHandler_Impl {
    fn DragEnter(
        &self,
        pdataobj: windows::core::Ref<IDataObject>,
        _grfkeystate: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        pdweffect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        self.0.state.blocked_file_drag.set(!self.enabled());
        if self.0.state.blocked_file_drag.get() {
            // SAFETY: OLE supplies a writable effect for this call.
            unsafe { *pdweffect = DROPEFFECT_NONE };
            return Ok(());
        }
        unsafe {
            let idata_obj = pdataobj.ok()?;
            let config = FORMATETC {
                cfFormat: CF_HDROP.0,
                ptd: std::ptr::null_mut() as _,
                dwAspect: DVASPECT_CONTENT.0,
                lindex: -1,
                tymed: TYMED_HGLOBAL.0 as _,
            };
            let cursor_position = POINT { x: pt.x, y: pt.y };
            self.1.set(DROPEFFECT_NONE);
            self.2.set(None);
            let mut paths = None;
            if self.0.state.is_dragging_text.get() {
                // GPUI still has the text that comes back into the window that it was dragged out of.
                paths = Some(SmallVec::new());
            } else if (*pdweffect & DROPEFFECT_COPY) != DROPEFFECT_NONE
                && idata_obj.QueryGetData(&config as _) == S_OK
                && let Some(mut idata) = idata_obj.GetData(&config as _).log_err()
                && !idata.u.hGlobal.is_invalid()
            {
                let hdrop = HDROP(idata.u.hGlobal.0);
                let mut names = SmallVec::<[PathBuf; 2]>::new();
                with_file_names(hdrop, |name| names.push(PathBuf::from(name)));
                ReleaseStgMedium(&mut idata);
                paths = (!names.is_empty()).then_some(names);
            }
            if let Some(paths) = paths {
                self.1.set(DROPEFFECT_COPY);
                let mut cursor_position = cursor_position;
                ScreenToClient(self.0.hwnd, &mut cursor_position)
                    .ok()
                    .log_err();
                let scale_factor = self.0.state.scale_factor.get();
                let input = PlatformInput::FileDrop(FileDropEvent::Entered {
                    position: logical_point(
                        cursor_position.x as f32,
                        cursor_position.y as f32,
                        scale_factor,
                    ),
                    paths: ExternalPaths(paths),
                });
                self.handle_drag_drop(input);
            }
            if self.1.get() == DROPEFFECT_NONE && (*pdweffect & DROPEFFECT_COPY) != DROPEFFECT_NONE
            {
                let accepted = self.0.state.accepted_content.get();
                if let Some(content) = Dropped::choose(idata_obj, accepted) {
                    self.1.set(DROPEFFECT_COPY);
                    let mut cursor_position = cursor_position;
                    ScreenToClient(self.0.hwnd, &mut cursor_position)
                        .ok()
                        .log_err();
                    let position = logical_point(
                        cursor_position.x as f32,
                        cursor_position.y as f32,
                        self.0.state.scale_factor.get(),
                    );
                    let event = content.enter_event(position);
                    self.2.set(Some(content));
                    self.handle_drag_drop(PlatformInput::FileDrop(event));
                }
            }
            *pdweffect = self.1.get();
            self.0
                .resources
                .drop_target_helper
                .DragEnter(self.0.hwnd, idata_obj, &cursor_position, *pdweffect)
                .log_err();
        }
        Ok(())
    }

    fn DragOver(
        &self,
        _grfkeystate: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        pdweffect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        if self.drag_is_blocked()? {
            // SAFETY: OLE supplies a writable effect for this call.
            unsafe { *pdweffect = DROPEFFECT_NONE };
            return Ok(());
        }
        let mut cursor_position = POINT { x: pt.x, y: pt.y };
        unsafe {
            *pdweffect = self.1.get();
            self.0
                .resources
                .drop_target_helper
                .DragOver(&cursor_position, *pdweffect)
                .log_err();
            ScreenToClient(self.0.hwnd, &mut cursor_position)
                .ok()
                .log_err();
        }
        if self.1.get() == DROPEFFECT_NONE {
            return Ok(());
        }
        let scale_factor = self.0.state.scale_factor.get();
        let input = PlatformInput::FileDrop(FileDropEvent::Pending {
            position: logical_point(
                cursor_position.x as f32,
                cursor_position.y as f32,
                scale_factor,
            ),
        });
        self.handle_drag_drop(input);

        Ok(())
    }

    fn DragLeave(&self) -> windows::core::Result<()> {
        if self.0.state.blocked_file_drag.get() {
            return Ok(());
        }
        unsafe {
            self.0.resources.drop_target_helper.DragLeave().log_err();
        }
        if self.1.replace(DROPEFFECT_NONE) == DROPEFFECT_NONE {
            return Ok(());
        }
        let input = PlatformInput::FileDrop(FileDropEvent::Exited);
        self.handle_drag_drop(input);

        Ok(())
    }

    fn Drop(
        &self,
        pdataobj: windows::core::Ref<IDataObject>,
        _grfkeystate: MODIFIERKEYS_FLAGS,
        pt: &POINTL,
        pdweffect: *mut DROPEFFECT,
    ) -> windows::core::Result<()> {
        if self.drag_is_blocked()? {
            // SAFETY: OLE supplies a writable effect for this call.
            unsafe { *pdweffect = DROPEFFECT_NONE };
            return Ok(());
        }
        let idata_obj = pdataobj.ok()?;
        let mut cursor_position = POINT { x: pt.x, y: pt.y };
        unsafe {
            *pdweffect = self.1.get();
            self.0
                .resources
                .drop_target_helper
                .Drop(idata_obj, &cursor_position, *pdweffect)
                .log_err();
            ScreenToClient(self.0.hwnd, &mut cursor_position)
                .ok()
                .log_err();
        }
        if self.1.replace(DROPEFFECT_NONE) == DROPEFFECT_NONE {
            return Ok(());
        }
        let scale_factor = self.0.state.scale_factor.get();
        let position = logical_point(
            cursor_position.x as f32,
            cursor_position.y as f32,
            scale_factor,
        );
        let events = match self.2.take() {
            None => vec![FileDropEvent::Submit { position }],
            Some(Dropped::Content(content)) => vec![match content.read(idata_obj) {
                Some(item) => FileDropEvent::ContentSubmit { position, item },
                None => FileDropEvent::Exited,
            }],
            Some(Dropped::Files(files)) => {
                let executor = self.0.resources.executor.background_executor();
                match files.receive(idata_obj, position, &executor) {
                    Received::Now(events) => events,
                    Received::Later(events, operation) => {
                        let (window, effect) = (self.0.clone(), self.1.clone());
                        let deliver = async move {
                            let mut events = events.await;
                            operation.finish(has_delivered(&events));
                            // The next drag may be over the window already.
                            while effect.get() != DROPEFFECT_NONE {
                                executor.timer(LATE_FILES_INTERVAL).await;
                            }
                            if !is_enabled(&window) {
                                events = vec![FileDropEvent::Exited];
                            }
                            for event in events {
                                let input = PlatformInput::FileDrop(event);
                                window.state.callbacks.dispatch_input(input);
                            }
                        };
                        self.0.resources.executor.spawn(deliver).detach();
                        return Ok(());
                    }
                }
            }
        };
        if let [.., FileDropEvent::Exited] = events[..] {
            // SAFETY: OLE supplies a writable effect for this call.
            unsafe { *pdweffect = DROPEFFECT_NONE };
        }
        for event in events {
            self.handle_drag_drop(PlatformInput::FileDrop(event));
        }

        Ok(())
    }
}

/// An accepted drag that the OS doesn't know yet.
struct PendingDrag {
    formats: DragFormats,
    picture: Option<DragPicture>,
}

/// What an OS drag offers, by clipboard format.
type DragFormats = Vec<(u32, Owned<HGLOBAL>)>;

fn drag_formats(payload: &ExternalDragPayload) -> Result<DragFormats> {
    match payload {
        ExternalDragPayload::Files(paths) => {
            Ok(vec![(CF_HDROP.0 as u32, drop_files_global(paths)?)])
        }
        ExternalDragPayload::Text(text) => text_formats(text),
    }
}

/// Runs the OS drag loop for the formats built by [`drag_formats`], with the picture at the pointer.
fn start_external_drag(hwnd: HWND, drag: PendingDrag) -> Result<DROPEFFECT> {
    let data_object = drag_data(drag.formats)?;
    if let Some(picture) = drag.picture {
        drag_picture::attach(&data_object, &picture).log_err();
    }
    // SAFETY: The source HWND and data object remain live throughout the OS drag loop.
    unsafe {
        Ok(SHDoDragDrop(
            Some(hwnd),
            &data_object,
            None::<&IDropSource>,
            DROPEFFECT_COPY,
        )?)
    }
}

fn drag_data(formats: DragFormats) -> Result<IDataObject> {
    // SAFETY: Each format and medium describe one supplied global allocation,
    // a valid moveable global holding data of that format, and both outlive the `SetData` call.
    // With `fRelease` set, a successful `SetData` takes ownership of `global`, so it is
    // forgotten rather than freed; on failure `?` returns and `global` frees it. The data
    // object keeps the data alive for as long as drop targets can query it.
    unsafe {
        let data_object: IDataObject = SHCreateDataObject(None, None, None::<&IDataObject>)?;
        for (id, global) in formats {
            let format = FORMATETC {
                cfFormat: u16::try_from(id)?,
                ptd: std::ptr::null_mut(),
                dwAspect: DVASPECT_CONTENT.0,
                lindex: -1,
                tymed: TYMED_HGLOBAL.0 as _,
            };
            let medium = STGMEDIUM {
                tymed: TYMED_HGLOBAL.0 as _,
                u: STGMEDIUM_0 { hGlobal: *global },
                pUnkForRelease: std::mem::ManuallyDrop::new(None),
            };
            data_object.SetData(&format, &medium, true)?;
            // `SetData` took ownership of the handle and frees it when the data object is released.
            // Dropping `global` would free it while drop targets can still read it.
            std::mem::forget(global);
        }
        Ok(data_object)
    }
}

fn drop_files_global(paths: &FileDragPaths) -> Result<Owned<HGLOBAL>> {
    let mut files = DropFiles::default();
    for (path, _) in paths.entries() {
        if let Err(error) = files.push(path) {
            log::warn!("start_external_drag skipped path: {error}");
        }
    }
    files.into_global()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CaptionButton {
    Minimize,
    Maximize,
    Close,
}

impl CaptionButton {
    fn from_hit(hit: u32) -> Option<Self> {
        match hit {
            HTMINBUTTON => Some(Self::Minimize),
            HTMAXBUTTON => Some(Self::Maximize),
            HTCLOSE => Some(Self::Close),
            _ => None,
        }
    }
}

/// Tracks capture separately from permission to perform the caption action.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum CaptionButtonPress {
    #[default]
    Idle,
    /// The app consumed the down but still needs a matching release.
    AppHandled,
    Held(CaptionButton),
}

impl CaptionButtonPress {
    fn is_held(self) -> bool {
        self != Self::Idle
    }
}

#[derive(Debug, Clone)]
struct ClickState {
    /// Each press keeps when Windows received it, in milliseconds since it started, and where.
    clicks: RefCell<ClickCounter<(u32, Point<DevicePixels>)>>,
    double_click_spatial_tolerance_width: Cell<i32>,
    double_click_spatial_tolerance_height: Cell<i32>,
    double_click_interval: Cell<Duration>,
}

impl ClickState {
    fn new() -> Self {
        let double_click_spatial_tolerance_width = unsafe { GetSystemMetrics(SM_CXDOUBLECLK) };
        let double_click_spatial_tolerance_height = unsafe { GetSystemMetrics(SM_CYDOUBLECLK) };
        let double_click_interval = Duration::from_millis(unsafe { GetDoubleClickTime() } as u64);

        ClickState {
            clicks: RefCell::default(),
            double_click_spatial_tolerance_width: Cell::new(double_click_spatial_tolerance_width),
            double_click_spatial_tolerance_height: Cell::new(double_click_spatial_tolerance_height),
            double_click_interval: Cell::new(double_click_interval),
        }
    }

    /// Counts a press that Windows received at `time`, the time of its message. A slow frame can
    /// delay handling it.
    fn update(&self, button: MouseButton, new_position: Point<DevicePixels>, time: u32) -> usize {
        let press = (time, new_position);
        self.clicks.borrow_mut().press(button, press, |&last| {
            self.is_double_click(last, new_position, time)
        })
    }

    fn system_update(&self, wparam: usize) {
        match wparam {
            // SPI_SETDOUBLECLKWIDTH
            29 => self
                .double_click_spatial_tolerance_width
                .set(unsafe { GetSystemMetrics(SM_CXDOUBLECLK) }),
            // SPI_SETDOUBLECLKHEIGHT
            30 => self
                .double_click_spatial_tolerance_height
                .set(unsafe { GetSystemMetrics(SM_CYDOUBLECLK) }),
            // SPI_SETDOUBLECLICKTIME
            32 => self
                .double_click_interval
                .set(Duration::from_millis(unsafe { GetDoubleClickTime() } as u64)),
            _ => {}
        }
    }

    #[inline]
    fn is_double_click(
        &self,
        (last_time, last_position): (u32, Point<DevicePixels>),
        new_position: Point<DevicePixels>,
        time: u32,
    ) -> bool {
        // SM_CXDOUBLECLK and SM_CYDOUBLECLK give the full size of a rectangle centered
        // on the first click. As in Win32 RECT, the right and bottom edges are excluded.
        let inside = |offset: i32, size: i32| (0..size).contains(&(offset + size / 2));
        let offset = new_position - last_position;

        // The clock starts again at zero every 49.7 days.
        let elapsed = Duration::from_millis(time.wrapping_sub(last_time).into());

        elapsed < self.double_click_interval.get()
            && inside(offset.x.0, self.double_click_spatial_tolerance_width.get())
            && inside(offset.y.0, self.double_click_spatial_tolerance_height.get())
    }
}

/// Removed from a window's style to make it fullscreen.
const FRAME_STYLE: WINDOW_STYLE = WINDOW_STYLE(
    WS_CAPTION.0 | WS_THICKFRAME.0 | WS_SYSMENU.0 | WS_MINIMIZEBOX.0 | WS_MAXIMIZEBOX.0,
);

/// Saved when a window becomes fullscreen and put back when it leaves.
const WINDOWED_STYLE: WINDOW_STYLE = WINDOW_STYLE(FRAME_STYLE.0 | WS_POPUP.0);

#[derive(Copy, Clone)]
enum Restore {
    Maximized(RestoreFrame),
    Fullscreen {
        style: WINDOW_STYLE,
        frame: RestoreFrame,
    },
}

#[derive(Copy, Clone)]
struct RestoreFrame {
    bounds: Bounds<DevicePixels>,
    monitor: HMONITOR,
    capture_scale: f32,
}

impl RestoreFrame {
    fn scale_factor(self) -> f32 {
        match get_scale_factor_for_monitor(self.monitor) {
            Ok(scale) => scale,
            Err(error) if error.code() == E_HANDLE => self.capture_scale,
            Err(error) => {
                gpui_util::log_err(&error);
                self.capture_scale
            }
        }
    }

    fn logical(self) -> Bounds<Pixels> {
        self.bounds.to_pixels(self.scale_factor())
    }

    /// Centers a frame that no display shows anymore on `display`, at its logical size.
    fn on_a_display(self, display: WindowsDisplay) -> Self {
        // SAFETY: MonitorFromRect reads the rect only for the duration of the call.
        let monitor = unsafe { MonitorFromRect(&screen_rect(self.bounds), MONITOR_DEFAULTTONULL) };
        if !monitor.is_invalid() {
            return self;
        }
        let work = display.visible_bounds();
        let bounds = Bounds::centered_at(work.center(), self.logical().size.min(&work.size));
        Self {
            bounds: bounds.to_device_pixels(display.scale_factor()),
            monitor: display.handle,
            capture_scale: display.scale_factor(),
        }
    }
}

#[repr(C)]
struct WINDOWCOMPOSITIONATTRIBDATA {
    attrib: u32,
    pv_data: *mut std::ffi::c_void,
    cb_data: usize,
}

#[repr(C)]
struct AccentPolicy {
    accent_state: u32,
    accent_flags: u32,
    gradient_color: u32,
    animation_id: u32,
}

type Color = (u8, u8, u8, u8);

/// WINDOWPLACEMENT uses workspace coordinates for top-level windows except tool windows.
#[derive(Clone, Copy, Default)]
struct WorkspaceOffset {
    x: i32,
    y: i32,
}

impl WorkspaceOffset {
    fn resolve(
        rect: RECT,
        style: WINDOW_EX_STYLE,
        current: HMONITOR,
        monitors: impl Iterator<Item = (HMONITOR, MONITORINFO)>,
        monitor_for_rect: impl Fn(&RECT) -> HMONITOR,
    ) -> Option<(HMONITOR, RECT)> {
        // At a work-area boundary both translations can be valid.
        monitors
            .filter_map(|(monitor, info)| {
                let screen = Self::new(style, &info).to_screen(rect);
                (monitor_for_rect(&screen) == monitor).then_some((monitor, screen))
            })
            .max_by_key(|(monitor, _)| *monitor == current)
    }

    fn new(style: WINDOW_EX_STYLE, info: &MONITORINFO) -> Self {
        if style.contains(WS_EX_TOOLWINDOW) {
            return Self::default();
        }
        Self {
            x: info.rcWork.left - info.rcMonitor.left,
            y: info.rcWork.top - info.rcMonitor.top,
        }
    }

    fn to_screen(self, rect: RECT) -> RECT {
        RECT {
            left: rect.left + self.x,
            top: rect.top + self.y,
            right: rect.right + self.x,
            bottom: rect.bottom + self.y,
        }
    }

    fn to_workspace(self, rect: RECT) -> RECT {
        RECT {
            left: rect.left - self.x,
            top: rect.top - self.y,
            right: rect.right - self.x,
            bottom: rect.bottom - self.y,
        }
    }
}

#[derive(Debug, Default, Clone)]
struct WindowBorderOffset {
    width_offset: Cell<i32>,
    height_offset: Cell<i32>,
    /// Distance from the window rect's top-left corner to the client area's, in device pixels.
    /// Without a system title bar only the visible DWM border remains above the client.
    left_offset: Cell<i32>,
    top_offset: Cell<i32>,
    caption_height: Cell<i32>,
}

impl WindowBorderOffset {
    fn set_top(&self, top: i32) {
        let delta = top - self.top_offset.replace(top);
        self.height_offset.set(self.height_offset.get() + delta);
    }

    fn new(
        style: WINDOW_STYLE,
        ex_style: WINDOW_EX_STYLE,
        dpi: u32,
        hide_title_bar: bool,
    ) -> anyhow::Result<Self> {
        let mut frame = RECT::default();
        unsafe { AdjustWindowRectExForDpi(&mut frame, style, false, ex_style, dpi)? };
        let top = if hide_title_bar { 0 } else { -frame.top };
        let this = Self::default();
        this.left_offset.set(-frame.left);
        this.top_offset.set(top);
        this.width_offset.set(frame.right - frame.left);
        this.height_offset.set(top + frame.bottom);
        this.caption_height.set(-frame.top);
        Ok(this)
    }

    /// Recomputes the frame from the window's current styles at `dpi`.
    fn update(&self, hwnd: HWND, dpi: u32, hide_title_bar: bool) -> anyhow::Result<()> {
        let style = WINDOW_STYLE(get_window_long(hwnd, GWL_STYLE) as _);
        let ex_style = WINDOW_EX_STYLE(get_window_long(hwnd, GWL_EXSTYLE) as _);
        let new = Self::new(style, ex_style, dpi, hide_title_bar)?;
        if hide_title_bar
            && !ex_style.contains(WS_EX_TOOLWINDOW)
            && let Ok(thickness) = visible_frame_thickness(hwnd)
        {
            new.set_top(thickness);
        }
        self.left_offset.set(new.left_offset.get());
        self.top_offset.set(new.top_offset.get());
        self.width_offset.set(new.width_offset.get());
        self.height_offset.set(new.height_offset.get());
        self.caption_height.set(new.caption_height.get());
        Ok(())
    }

    fn invisible_borders(&self, thickness: i32) -> Edges<DevicePixels> {
        let (left, _, right, bottom) = self.sides();
        Edges {
            top: DevicePixels(0),
            right: DevicePixels(right - thickness),
            bottom: DevicePixels(bottom - thickness),
            left: DevicePixels(left - thickness),
        }
    }

    fn window_rect_for_frame(&self, frame: Bounds<DevicePixels>, thickness: i32) -> RECT {
        screen_rect(frame.extend(self.invisible_borders(thickness)))
    }

    fn frame_for_window_rect(&self, rect: RECT, thickness: i32) -> Bounds<DevicePixels> {
        rect_bounds(rect).extend(
            self.invisible_borders(thickness)
                .map(|side| DevicePixels(-side.0)),
        )
    }

    fn caption_height(&self) -> i32 {
        self.caption_height.get()
    }

    /// Frame thickness on the left, top, right and bottom, in device pixels.
    fn sides(&self) -> (i32, i32, i32, i32) {
        let (width, height) = (self.width_offset.get(), self.height_offset.get());
        let left = self.left_offset.get().clamp(0, width.max(0));
        let top = self.top_offset.get().clamp(0, height.max(0));
        (left, top, width - left, height - top)
    }
}

const WINDOW_CLASS_NAME: PCWSTR = w!("GPUI::Window");

fn register_window_class(icon_handle: HICON) {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let wc = WNDCLASSW {
            lpfnWndProc: Some(window_procedure),
            hIcon: icon_handle,
            lpszClassName: PCWSTR(WINDOW_CLASS_NAME.as_ptr()),
            style: CS_HREDRAW | CS_VREDRAW,
            hInstance: get_module_handle().into(),
            hbrBackground: unsafe { CreateSolidBrush(COLORREF(0x00000000)) },
            ..Default::default()
        };
        unsafe { RegisterClassW(&wc) };
    });
}

unsafe extern "system" fn window_procedure(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_NCCREATE {
        let window_params = unsafe { &*(lparam.0 as *const CREATESTRUCTW) };
        let window_creation_context = window_params.lpCreateParams as *mut WindowCreateContext;
        let window_creation_context = unsafe { &mut *window_creation_context };
        return match WindowsWindowInner::new(window_creation_context, hwnd) {
            Ok(window_state) => {
                let weak = Box::new(Rc::downgrade(&window_state));
                unsafe { set_window_long(hwnd, GWLP_USERDATA, Box::into_raw(weak) as isize) };
                window_creation_context.inner = Some(Ok(window_state));
                unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
            }
            Err(error) => {
                window_creation_context.inner = Some(Err(error));
                LRESULT(0)
            }
        };
    }

    let ptr = get_window_long(hwnd, GWLP_USERDATA) as *mut Weak<WindowsWindowInner>;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let inner = unsafe { &*ptr };
    let result = if let Some(inner) = inner.upgrade() {
        if msg == WM_NCDESTROY {
            inner.dialog_owner.close();
        }
        let result = match inner.handle_msg(hwnd, msg, wparam, lparam) {
            Some(result) => LRESULT(result),
            // SAFETY: Forward the original, unhandled message while the window is live.
            None => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
        };
        // WM_SHOWWINDOW can precede the visibility change. Let DefWindowProc
        // deliver nested size messages and restore the frame callback first.
        if matches!(msg, WM_WINDOWPOSCHANGED | WM_STYLECHANGED | WM_SIZE) {
            inner.wake_vsync_if_shown();
        }
        result
    } else {
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    };

    if msg == WM_NCDESTROY {
        unsafe { set_window_long(hwnd, GWLP_USERDATA, 0) };
        unsafe { drop(Box::from_raw(ptr)) };
    }

    result
}

fn get_module_handle() -> HMODULE {
    unsafe {
        let mut h_module = std::mem::zeroed();
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            WINDOW_CLASS_NAME,
            &mut h_module,
        )
        .expect("Unable to get module handle"); // this should never fail

        h_module
    }
}

fn file_drop_target(window: &Rc<WindowsWindowInner>) -> (HWND, IDropTarget) {
    let window_handle = window.hwnd;
    let handler = WindowsDragDropHandler::new(window.clone());
    // The lifetime of `IDropTarget` is handled by Windows, it won't release until
    // we call `RevokeDragDrop`.
    (window_handle, handler.into())
}

fn register_drag_drop(window: &Rc<WindowsWindowInner>) -> Result<()> {
    let (window_handle, drag_drop_handler) = file_drop_target(window);
    // SAFETY: The target belongs to this HWND. Windows holds a reference until RevokeDragDrop.
    unsafe {
        RegisterDragDrop(window_handle, &drag_drop_handler)
            .context("unable to register drag-drop event")?;
    }
    Ok(())
}

fn screen_rect(bounds: Bounds<DevicePixels>) -> RECT {
    RECT {
        left: bounds.left().0,
        top: bounds.top().0,
        right: bounds.right().0,
        bottom: bounds.bottom().0,
    }
}

/// Asks Windows to activate a window. Windows may deny it. A launcher forwarding an open request can
/// grant permission with `AllowSetForegroundWindow`.
pub(crate) fn request_foreground(window: HWND) {
    // SAFETY: Both calls accept a handle that is no longer valid.
    unsafe {
        let allowed = SetForegroundWindow(window).as_bool();
        // The desktop of the tests never gets the foreground. Some builds of Windows then keep the
        // active window, which the tests look at.
        if cfg!(test) && !allowed {
            let _ = SetActiveWindow(window);
        }
    }
}

fn rect_bounds(rect: RECT) -> Bounds<DevicePixels> {
    Bounds::from_corners(
        point(DevicePixels(rect.left), DevicePixels(rect.top)),
        point(DevicePixels(rect.right), DevicePixels(rect.bottom)),
    )
}

/// Returns the display that a window covers if it opens maximized or fullscreen, and its restore
/// frame with the display that one is on.
///
/// Logical coordinates can overlap at different scales; prefer the display that the app named, or
/// the primary one if it named none, then the first matching monitor in enumeration order.
fn restore_bounds(
    named: Option<WindowsDisplay>,
    primary: WindowsDisplay,
    bounds: WindowBounds,
) -> (WindowsDisplay, WindowsDisplay, Bounds<DevicePixels>) {
    let requested = bounds.get_bounds();
    let display_for_monitor =
        |monitor| WindowsDisplay::new(WindowsDisplay::display_id_for_monitor(monitor));
    let (covers, shown_on) = displays_for_saved_bounds(
        named.map(|display| display.handle),
        primary.handle,
        available_monitors(),
        matches!(bounds, WindowBounds::Windowed(_)),
        |monitor| {
            display_for_monitor(monitor)
                .is_some_and(|display| display.check_given_bounds(requested))
        },
    );
    if let Some(display) = shown_on.and_then(display_for_monitor) {
        let target = display_for_monitor(covers).unwrap_or(display);
        let frame = requested.to_device_pixels(display.scale_factor());
        return (target, display, frame);
    }
    let target = named.unwrap_or(primary);
    let work = target.visible_bounds();
    let fallback = Bounds::centered_at(work.center(), DEFAULT_WINDOW_SIZE.min(&work.size));
    (
        target,
        target,
        fallback.to_device_pixels(target.scale_factor()),
    )
}

fn keep_title_bar_on_screen(
    mut frame: Bounds<DevicePixels>,
    display: WindowsDisplay,
) -> Bounds<DevicePixels> {
    let top_edge = RECT {
        left: frame.left().0,
        top: frame.top().0,
        right: frame.right().0,
        bottom: frame.top().0 + 1,
    };
    // SAFETY: `top_edge` outlives the call.
    if unsafe { MonitorFromRect(&top_edge, MONITOR_DEFAULTTONULL) }.is_invalid() {
        let work = display.visible_bounds();
        frame.origin.y = work.to_device_pixels(display.scale_factor()).top();
    }
    frame
}

fn system_backdrop(
    previous: WindowBackgroundAppearance,
    next: WindowBackgroundAppearance,
) -> Option<DWM_SYSTEMBACKDROP_TYPE> {
    use WindowBackgroundAppearance::*;

    match next {
        MicaBackdrop => Some(DWMSBT_MAINWINDOW),
        MicaAltBackdrop => Some(DWMSBT_TABBEDWINDOW),
        // The accent policy doesn't clear a system backdrop. Leave DWM's default
        // alone until the window has used Mica.
        Opaque | Transparent | Blurred => match previous {
            MicaBackdrop | MicaAltBackdrop => Some(DWMSBT_NONE),
            Opaque | Transparent | Blurred => None,
        },
    }
}

fn apply_background_appearance(
    hwnd: HWND,
    build_number: u32,
    current: &Cell<WindowBackgroundAppearance>,
    next: WindowBackgroundAppearance,
) -> Result<()> {
    use WindowBackgroundAppearance::{Blurred, MicaAltBackdrop, MicaBackdrop, Opaque, Transparent};

    // Nothing draws Mica before build 22621, and a window that isn't opaque is
    // cleared to transparent, which would show black.
    let next = match next {
        MicaBackdrop | MicaAltBackdrop if build_number < 22621 => Opaque,
        next => next,
    };
    if build_number >= 22621
        && let Some(backdrop) = system_backdrop(current.get(), next)
    {
        // SAFETY: DWM reads one DWM_SYSTEMBACKDROP_TYPE for the duration of the call.
        unsafe {
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_SYSTEMBACKDROP_TYPE,
                (&raw const backdrop).cast(),
                std::mem::size_of_val(&backdrop) as u32,
            )?;
        }
    }

    current.set(next);
    match next {
        // Mica is drawn by DWM, so an accent left from `Transparent` or `Blurred` is removed.
        Opaque | MicaBackdrop | MicaAltBackdrop => {
            set_window_composition_attribute(hwnd, build_number, None, 0)
        }
        Transparent => set_window_composition_attribute(hwnd, build_number, None, 2),
        Blurred => set_window_composition_attribute(hwnd, build_number, Some((0, 0, 0, 0)), 4),
    }
    Ok(())
}

fn visible_frame_thickness(hwnd: HWND) -> Result<i32> {
    let mut thickness = 0u32;
    // SAFETY: The attribute writes a UINT into the supplied buffer.
    unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_VISIBLE_FRAME_BORDER_THICKNESS,
            (&raw mut thickness).cast(),
            std::mem::size_of_val(&thickness) as u32,
        )?;
    }
    Ok(thickness as i32)
}

fn visible_frame_rect(hwnd: HWND) -> Result<RECT> {
    let mut frame = RECT::default();
    // SAFETY: The attribute writes a RECT into the supplied buffer of that size.
    unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            (&raw mut frame).cast(),
            std::mem::size_of::<RECT>() as u32,
        )?;
    }
    Ok(frame)
}

/// Pop-ups are created as overlapped windows, which Windows 11 outlines with its window border.
fn hide_dwm_border(hwnd: HWND, windows_build_number: u32) {
    // DWMWA_BORDER_COLOR is available only on Windows 11 (build 22000) or later
    if windows_build_number < 22000 {
        return;
    }

    let color = DWMWA_COLOR_NONE;
    unsafe {
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_BORDER_COLOR,
            &color as *const _ as *const _,
            std::mem::size_of_val(&color) as u32,
        )
        .log_err();
    }
}

fn set_window_composition_attribute(
    hwnd: HWND,
    windows_build_number: u32,
    color: Option<Color>,
    state: u32,
) {
    if windows_build_number < 17763 {
        return;
    }

    unsafe {
        type SetWindowCompositionAttributeType =
            unsafe extern "system" fn(HWND, *mut WINDOWCOMPOSITIONATTRIBDATA) -> BOOL;
        let module_name = PCSTR::from_raw(c"user32.dll".as_ptr() as *const u8);
        if let Some(user32) = GetModuleHandleA(module_name)
            .context("Unable to get user32.dll handle")
            .log_err()
        {
            let func_name = PCSTR::from_raw(c"SetWindowCompositionAttribute".as_ptr() as *const u8);
            let Some(raw_set_window_composition_attribute) = GetProcAddress(user32, func_name)
            else {
                return;
            };
            let set_window_composition_attribute: SetWindowCompositionAttributeType =
                std::mem::transmute(raw_set_window_composition_attribute);
            let mut color = color.unwrap_or_default();
            let is_acrylic = state == 4;
            if is_acrylic && color.3 == 0 {
                color.3 = 1;
            }
            let accent = AccentPolicy {
                accent_state: state,
                accent_flags: if is_acrylic { 0 } else { 2 },
                gradient_color: (color.0 as u32)
                    | ((color.1 as u32) << 8)
                    | ((color.2 as u32) << 16)
                    | ((color.3 as u32) << 24),
                animation_id: 0,
            };
            let mut data = WINDOWCOMPOSITIONATTRIBDATA {
                attrib: 0x13,
                pv_data: &accent as *const _ as *mut _,
                cb_data: std::mem::size_of::<AccentPolicy>(),
            };
            let _ = set_window_composition_attribute(hwnd, &mut data as *mut _ as _);
        }
    }
}

// When the platform title bar is hidden, Windows may think that our application is meant to appear 'fullscreen'
// and will stop the taskbar from appearing on top of our window. Prevent this.
// https://devblogs.microsoft.com/oldnewthing/20250522-00/?p=111211
fn set_non_rude_hwnd(hwnd: HWND, non_rude: bool) {
    if non_rude {
        unsafe { SetPropW(hwnd, w!("NonRudeHWND"), Some(HANDLE(1 as _))) }.log_err();
    } else {
        unsafe { RemovePropW(hwnd, w!("NonRudeHWND")) }.log_err();
    }
}

/// Whether the window's contents can reach the screen: it's shown, not
/// minimized, and not cloaked by DWM, which hides windows on other virtual
/// desktops without changing their visible state.
fn is_window_presentable(hwnd: HWND) -> bool {
    is_shown_and_not_minimized(hwnd) && !is_cloaked(hwnd)
}

fn is_shown_and_not_minimized(hwnd: HWND) -> bool {
    // SAFETY: These queries take a window handle and no pointers.
    unsafe { IsWindowVisible(hwnd).as_bool() && !IsIconic(hwnd).as_bool() }
}

fn is_cloaked(hwnd: HWND) -> bool {
    window_cloaked(hwnd).unwrap_or(false)
}

fn window_cloaked(hwnd: HWND) -> Option<bool> {
    let mut cloaked = 0u32;
    // SAFETY: DWMWA_CLOAKED writes a DWORD into the supplied buffer.
    unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED,
            (&raw mut cloaked).cast(),
            std::mem::size_of::<u32>() as u32,
        )
    }
    .ok()
    .map(|()| cloaked != 0)
}

#[cfg(test)]
pub(crate) mod tests {
    mod input;
    mod promised_files;

    use super::{
        CaptionButton, ClickState, WindowBorderOffset, drop_files_global, system_backdrop,
    };
    use anyhow::Context as _;
    use gpui::{Bounds, DevicePixels, FileDragPaths, MouseButton, point, px, size};
    use std::{cell::Cell, path::PathBuf, time::Duration};
    use windows::Win32::UI::Shell::HDROP;
    use windows::Win32::UI::WindowsAndMessaging::{HTCAPTION, HTCLOSE, HTMAXBUTTON, HTMINBUTTON};

    #[test]
    fn closing_a_window_cancels_its_queued_file_drag() -> anyhow::Result<()> {
        use super::{WindowGraphics, WindowsWindow};
        use gpui::{ExternalDragPayload, PlatformWindow, WindowBounds, WindowKind, WindowParams};
        use std::rc::Rc;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |_, hwnd, bounds| {
                let owner = platform
                    .window_for_test(hwnd)
                    .context("missing test window")?;
                let resources = &owner.resources;
                let params = WindowParams {
                    window_bounds: WindowBounds::Windowed(bounds),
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
                let inner =
                    resources.create_window(owner.handle, &params, WindowGraphics::Unrendered)?;
                resources.registry.register(&inner)?;
                let window = WindowsWindow {
                    inner: inner.clone(),
                };

                let payload = ExternalDragPayload::Files(FileDragPaths::new([(
                    PathBuf::from(r"C:\Temp\file.txt"),
                    false,
                )]));
                anyhow::ensure!(window.start_external_drag(&payload));
                anyhow::ensure!(inner.state.pending_external_drag.borrow().is_some());
                drop(window);
                anyhow::ensure!(!inner.destroyed.get());
                anyhow::ensure!(
                    inner.state.pending_external_drag.take().is_none(),
                    "the queued message can still start an OLE drag after close"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn debug_state_distinguishes_cached_native_and_destroyed_windows() -> anyhow::Result<()> {
        use anyhow::ensure;
        use gpui::{AsyncApp, Platform, PlatformWindow, WindowBounds};
        use std::rc::Rc;
        use windows::Win32::UI::WindowsAndMessaging::DestroyWindow;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let snapshot = AsyncApp::update(cx, |cx| cx.debug_state());
                let window = &snapshot["windows"][0]["platform"];
                let native = &window["native"];
                ensure!(native["visible"] == false);
                ensure!(native["active"] == false);
                ensure!(native["minimized"] == false);
                ensure!(native["monitor_matches_cache"] == true);
                ensure!(
                    native["frame"].is_object() && native["frame"] == window["cached"]["frame"]
                );
                ensure!(native["placement"]["normal_position"].is_object());
                ensure!(
                    snapshot["platform"]["registered_window_ids"]
                        == serde_json::json!([inner.handle.window_id().as_u64()])
                );

                let scale = inner.state.scale_factor.replace(0.5);
                let stale = AsyncApp::update(cx, |cx| cx.debug_state());
                inner.state.scale_factor.set(scale);
                let stale = &stale["windows"][0]["platform"];
                ensure!(stale["cached"]["scale_factor"] == 0.5);
                ensure!(stale["native"]["scale_factor"] == scale);
                ensure!(stale["native"]["dpi"] == native["dpi"]);
                ensure!(native["dpi"].is_u64());

                // SAFETY: The hidden HWND belongs to this test's UI thread.
                unsafe {
                    DestroyWindow(hwnd)?;
                }
                let destroyed = super::WindowsWindow { inner }.debug_state();
                ensure!(destroyed["destroyed"] == true);
                ensure!(destroyed["native"].is_null());
                ensure!(platform.debug_state()["registered_window_ids"] == serde_json::json!([]));
                Ok(())
            },
        )?
    }

    #[cfg(feature = "d3d11")]
    #[test]
    fn a_scene_the_window_shows_is_not_presented_again() -> anyhow::Result<()> {
        use crate::messages::{WM_GPUI_GPU_DEVICE_LOST, WM_GPUI_PRESENTABILITY_CHANGED};
        use anyhow::ensure;
        use gpui::{
            DrawOutcome::{Presented, Unchanged},
            PlatformWindow, Scene, WindowBackgroundAppearance, WindowBounds,
        };
        use std::{borrow::Cow, mem::ManuallyDrop, rc::Rc};
        use windows::Win32::UI::WindowsAndMessaging::{
            SIZE_RESTORED, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOZORDER, SendMessageW, SetWindowPos,
            WM_SHOWWINDOW, WM_SIZE,
        };

        fn scene_with_quad(left: f32) -> Scene {
            let bounds = Bounds::new(point(px(left), px(0.)), size(px(10.), px(10.))).scale(1.);
            let mut scene = Scene::default();
            scene.insert_primitive(gpui::Quad {
                bounds,
                content_mask: gpui::ContentMask { bounds },
                background: gpui::red().into(),
                ..Default::default()
            });
            scene.finish();
            scene
        }

        let platform = Rc::new(crate::WindowsPlatform::new(false)?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |_, hwnd, _| {
                let inner = platform.window_for_test(hwnd).context("missing window")?;
                // Only the scenes below reach the renderer.
                inner.state.callbacks.request_frame.take();
                inner.state.callbacks.resize.take();
                // The window still belongs to GPUI, so don't destroy it with this handle.
                let window = ManuallyDrop::new(super::WindowsWindow { inner });
                let scene = scene_with_quad(0.);
                let shown = |scene: &Scene| {
                    ensure!(window.draw_if_changed(scene) == Presented);
                    ensure!(window.draw_if_changed(scene) == Unchanged);
                    ensure!(window.draw_if_changed(scene) == Unchanged);
                    Ok(())
                };
                let send = |message, wparam| {
                    // SAFETY: The test owns this live HWND, and these messages carry no pointers.
                    unsafe { SendMessageW(hwnd, message, Some(super::WPARAM(wparam)), None) };
                };

                shown(&scene).context("first frame")?;
                shown(&scene_with_quad(20.)).context("another scene")?;
                shown(&scene).context("the first scene again")?;

                send(WM_SIZE, SIZE_RESTORED as usize);
                shown(&scene).context("restored")?;
                send(WM_SHOWWINDOW, 1);
                shown(&scene).context("shown")?;
                send(
                    WM_GPUI_PRESENTABILITY_CHANGED,
                    window.resources.validation_number,
                );
                shown(&scene).context("uncloaked")?;

                // SAFETY: The test owns this live HWND.
                unsafe {
                    SetWindowPos(
                        hwnd,
                        None,
                        0,
                        0,
                        500,
                        350,
                        SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
                    )?;
                }
                shown(&scene).context("resized")?;

                window.set_background_appearance(WindowBackgroundAppearance::Transparent);
                shown(&scene).context("another background")?;

                window.sprite_atlas().get_or_insert_with(
                    gpui::AtlasKey::Image(gpui::RenderImageParams {
                        image_id: gpui::ImageId(0),
                        frame_index: 0,
                    }),
                    &mut || {
                        let size = size(DevicePixels(1), DevicePixels(1));
                        Ok(Some((size, Cow::Borrowed(&[0; 4]))))
                    },
                )?;
                shown(&scene).context("written atlas")?;

                let session = crate::graphics::GraphicsSession::new(false)?;
                // SAFETY: The session outlives the synchronous message.
                unsafe {
                    SendMessageW(
                        hwnd,
                        WM_GPUI_GPU_DEVICE_LOST,
                        Some(super::WPARAM(window.resources.validation_number)),
                        Some(super::LPARAM(std::ptr::from_ref(&session) as isize)),
                    );
                }
                // Nothing is presented until GPUI rebuilds the scene, so nothing counts as shown.
                ensure!(window.draw_if_changed(&scene) == Presented);
                ensure!(window.draw_if_changed(&scene) == Presented);
                window.state.renderer.borrow_mut().mark_drawable();
                shown(&scene).context("recovered device")
            },
        )?
    }

    /// A shader that inverts a texture and that nothing has compiled yet, as those are found by the address of their
    /// source.
    #[cfg(feature = "d3d11")]
    fn new_effect_shader() -> gpui::EffectShader {
        let source = "
            @group(0) @binding(0) var frame: texture_2d<f32>;
            @vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
                return vec4f(f32(i & 1u) * 4. - 1., f32(i >> 1u) * 4. - 1., 0., 1.);
            }
            @fragment fn fragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
                return vec4f(1.) - textureLoad(frame, vec2i(at.xy), 0);
            }
        ";
        gpui::EffectShader {
            label: "test_glass",
            source: Box::leak(source.to_owned().into()),
            half_source: None,
        }
    }

    #[cfg(feature = "d3d11")]
    #[test]
    fn a_window_defers_a_frame_that_lacks_a_part_of_a_group() -> anyhow::Result<()> {
        use anyhow::ensure;
        use gpui::{
            BackdropEffect,
            DrawOutcome::{Deferred, Presented},
            EffectBinding, EffectBlend, EffectContents, EffectFormat, EffectImage, EffectStep,
            EffectTarget, EffectTexture, PaintCustom, PlatformWindow, Scene, WindowBounds,
        };
        use std::{mem::ManuallyDrop, rc::Rc, time::Duration};

        let platform = Rc::new(crate::WindowsPlatform::new(false)?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).context("missing window")?;
                // Only the scenes below reach the renderer.
                inner.state.callbacks.request_frame.take();
                inner.state.callbacks.resize.take();
                // The window still belongs to GPUI, so don't destroy it with this handle.
                let window = ManuallyDrop::new(super::WindowsWindow { inner });
                let bounds = Bounds::new(point(px(0.), px(0.)), size(px(8.), px(8.))).scale(1.);
                let kept = Rc::new(EffectImage {
                    texture: EffectTexture {
                        size: [8, 8],
                        format: EffectFormat::Rgba8Unorm,
                        mip_levels: 1,
                    },
                    contents: EffectContents::Kept,
                });
                let effect = |bindings, target| {
                    Rc::new(BackdropEffect {
                        bounds,
                        textures: Vec::new(),
                        steps: vec![EffectStep::Draw {
                            shader: new_effect_shader(),
                            vertex: "vertex",
                            fragment: "fragment",
                            bindings,
                            target,
                            blend: EffectBlend::Replace,
                            vertices: 0..3,
                            area: Some(bounds),
                        }],
                    })
                };
                let start = effect(
                    vec![EffectBinding::Frame, EffectBinding::Image(kept.clone())],
                    EffectTarget::Kept,
                );
                let end = effect(vec![EffectBinding::Image(kept)], EffectTarget::Frame);
                let draw = |effects: &[&Rc<BackdropEffect>]| {
                    let mut scene = Scene::default();
                    for effect in effects {
                        let clip = gpui::ContentMask { bounds };
                        scene.insert_primitive(PaintCustom::backdrop_effect(
                            Rc::clone(effect),
                            clip,
                        ));
                    }
                    scene.finish();
                    let outcome = window.draw(&scene);
                    // GPUI has to build another scene if the renderer asks for one without effects.
                    (outcome, window.state.force_render_pending.take())
                };
                let shows = async |effects: &[&Rc<BackdropEffect>]| {
                    for _ in 0..3000 {
                        // An app paints effects only while it is told that they work.
                        if window.supports_backdrop_effects() && draw(effects) == (Presented, false)
                        {
                            return true;
                        }
                        cx.background_executor()
                            .timer(Duration::from_millis(10))
                            .await;
                    }
                    false
                };

                ensure!(draw(&[]) == (Presented, false));
                ensure!(draw(&[&start]) == (Presented, true));
                ensure!(shows(&[&start]).await, "the first effect was never drawn");
                ensure!(draw(&[&start, &end]) == (Deferred, false));
                ensure!(shows(&[&start, &end]).await, "the group was never drawn");
                Ok(())
            },
        )?
    }

    #[cfg(feature = "d3d11")]
    #[test]
    fn a_window_draws_something_else_until_its_effect_can_be_drawn() -> anyhow::Result<()> {
        use crate::messages::WM_GPUI_FORCE_UPDATE_WINDOW;
        use anyhow::ensure;
        use gpui::{
            AppContext, BackdropEffect, EffectBinding, EffectBlend, EffectShader, EffectStep,
            EffectTarget, IntoElement, Styled, WindowBounds, WindowOptions, canvas,
        };
        use std::{cell::RefCell, rc::Rc, time::Duration};
        use windows::Win32::UI::WindowsAndMessaging::SendMessageW;

        /// Paints an effect if it can, and notes whether it could.
        struct Glass {
            shader: EffectShader,
            painted: Rc<RefCell<Vec<bool>>>,
        }

        impl gpui::Render for Glass {
            fn render(
                &mut self,
                _: &mut gpui::Window,
                _: &mut gpui::Context<Self>,
            ) -> impl IntoElement {
                let (shader, painted) = (self.shader, self.painted.clone());
                canvas(
                    |_, _, _| {},
                    move |bounds, _, window, _| {
                        let supported = window.supports_backdrop_effects();
                        painted.borrow_mut().push(supported);
                        if !supported {
                            return;
                        }
                        let bounds = bounds.scale(window.scale_factor());
                        window.paint_backdrop_effect(Rc::new(BackdropEffect {
                            bounds,
                            textures: Vec::new(),
                            steps: vec![EffectStep::Draw {
                                shader,
                                vertex: "vertex",
                                fragment: "fragment",
                                bindings: vec![EffectBinding::Frame],
                                target: EffectTarget::Frame,
                                blend: EffectBlend::Replace,
                                vertices: 0..3,
                                area: Some(bounds),
                            }],
                        }));
                    },
                )
                .size_full()
            }
        }

        let shader = new_effect_shader();
        let platform = Rc::new(crate::WindowsPlatform::new(false)?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let painted = Rc::new(RefCell::new(Vec::new()));
                let glass = Glass {
                    shader,
                    painted: painted.clone(),
                };
                let options = WindowOptions {
                    show: false,
                    inactive_frame_interval: None,
                    ..Default::default()
                };
                let handle = cx.open_window(options, |_, cx| cx.new(|_| glass)).await?;
                let hwnd = handle.update(cx, |_, window, _| window_hwnd(window))?;
                let window = platform.window_for_test(hwnd).context("missing window")?;
                // SAFETY: The test owns this live HWND, and the message carries no pointers.
                unsafe {
                    SendMessageW(
                        hwnd,
                        WM_GPUI_FORCE_UPDATE_WINDOW,
                        Some(super::WPARAM(window.resources.validation_number)),
                        None,
                    );
                }
                ensure!(
                    painted.borrow().contains(&false),
                    "the held frame was not replaced at once: {painted:?}"
                );
                ensure!(!window.state.renderer.borrow().holds_frame());
                for _ in 0..3000 {
                    if painted.borrow().last() == Some(&true) {
                        break;
                    }
                    cx.background_executor()
                        .timer(Duration::from_millis(10))
                        .await;
                }
                ensure!(
                    painted.borrow().last() == Some(&true),
                    "the window did not draw again when the shader was ready: {painted:?}"
                );
                ensure!(!window.state.renderer.borrow().holds_frame());
                ensure!(window.state.renderer.borrow().supports_backdrop_effects());
                Ok(())
            },
        )?
    }

    #[test]
    fn a_hidden_window_does_not_require_vsync() -> anyhow::Result<()> {
        use crate::vsync_worker::VsyncWorker;
        use gpui::{FrameRequestSource, WindowBounds};
        use std::rc::Rc;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |_, hwnd, _| {
                let window = platform.window_for_test(hwnd).unwrap();
                let vsync = window.resources.registry.vsync_windows().upgrade().unwrap();
                let worker = VsyncWorker::default();
                anyhow::ensure!(vsync.contains(hwnd));
                let needs_vsync =
                    vsync.request_frames(&worker, None, FrameRequestSource::LocalSchedule);
                anyhow::ensure!(!needs_vsync);
                Ok(())
            },
        )?
    }

    #[test]
    fn a_cloaked_window_polls_at_cover_cadence_without_vsync() -> anyhow::Result<()> {
        use crate::vsync_worker::VsyncWorker;
        use crate::window::cover::COVER_CHECK_INTERVAL;
        use gpui::{FrameRequestSource, WindowBounds};
        use std::rc::Rc;
        use windows::Win32::Graphics::Dwm::{DWMWA_CLOAK, DwmSetWindowAttribute};

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (_handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let cloak: u32 = 1;
                // SAFETY: The test owns this live HWND on the calling thread and passes a u32 BOOL.
                unsafe {
                    DwmSetWindowAttribute(
                        hwnd,
                        DWMWA_CLOAK,
                        (&raw const cloak).cast(),
                        std::mem::size_of::<u32>() as u32,
                    )?;
                }

                let test_worker = VsyncWorker::default();
                let needs_vsync =
                    vsync.request_frames(&test_worker, None, FrameRequestSource::LocalSchedule);
                anyhow::ensure!(
                    !needs_vsync,
                    "a cloaked window must not keep the vsync thread running DwmFlush"
                );
                anyhow::ensure!(
                    test_worker.idle_check_interval() == COVER_CHECK_INTERVAL,
                    "a cloaked window must poll at COVER_CHECK_INTERVAL to notice uncloaking"
                );

                let uncloak: u32 = 0;
                // SAFETY: Same live HWND on the calling thread.
                unsafe {
                    DwmSetWindowAttribute(
                        hwnd,
                        DWMWA_CLOAK,
                        (&raw const uncloak).cast(),
                        std::mem::size_of::<u32>() as u32,
                    )?;
                }
                let needs_vsync =
                    vsync.request_frames(&test_worker, None, FrameRequestSource::LocalSchedule);
                anyhow::ensure!(
                    needs_vsync && is_invalidated(hwnd),
                    "an uncloaked window must immediately invalidate and resume vsync"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn an_accessibility_request_during_another_one_is_declined() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            UI::{
                Accessibility::UiaRootObjectId,
                WindowsAndMessaging::{SendMessageW, WM_GETOBJECT},
            },
        };

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |_, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let request_root = || {
                    // SAFETY: The HWND belongs to this UI thread and the message carries only values.
                    unsafe {
                        SendMessageW(
                            hwnd,
                            WM_GETOBJECT,
                            Some(WPARAM(0)),
                            Some(LPARAM(UiaRootObjectId as isize)),
                        )
                    }
                };
                let in_use = inner.hold_accessibility_adapter();
                let nested = request_root();
                drop(in_use);
                anyhow::ensure!(nested.0 == 0, "a busy adapter answered with {nested:?}");
                anyhow::ensure!(
                    request_root().0 != 0,
                    "the adapter didn't answer once it was free"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn redundant_frame_requests_invalidate_a_window_once() -> anyhow::Result<()> {
        use gpui::{FrameRequestSource, WindowBounds};
        use std::rc::Rc;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                handle.update(cx, |_, window, _| {
                    window.refresh();
                    window.refresh();
                })?;
                let mut invalidations = 0;
                let active = vsync.request_frames_with(
                    &worker,
                    None,
                    FrameRequestSource::LocalSchedule,
                    |target| {
                        if target == hwnd {
                            invalidations += 1;
                        }
                        Ok(())
                    },
                );
                anyhow::ensure!(active, "a refreshed window did not keep vsync active");
                anyhow::ensure!(
                    invalidations == 1,
                    "redundant refreshes invalidated {invalidations} times"
                );
                paint(hwnd)?;
                anyhow::ensure!(!request_frames(&vsync, &worker) && !is_invalidated(hwnd));
                Ok(())
            },
        )?
    }

    #[test]
    fn two_windows_share_one_vsync_scan_without_duplicate_invalidation() -> anyhow::Result<()> {
        use gpui::{FrameRequestSource, WindowBounds};
        use std::rc::Rc;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (first, first_hwnd, vsync) =
                    open_idle_vsync_window(cx, &platform, &worker).await?;
                let (_second, second_hwnd, _) =
                    open_idle_vsync_window(cx, &platform, &worker).await?;
                first.update(cx, |_, window, _| window.refresh())?;
                platform
                    .window_for_test(second_hwnd)
                    .unwrap()
                    .request_vsync_frame();
                platform
                    .window_for_test(second_hwnd)
                    .unwrap()
                    .request_vsync_frame();

                let mut seen = Vec::new();
                vsync.request_frames_with(
                    &worker,
                    None,
                    FrameRequestSource::NativeCallback,
                    |target| {
                        seen.push(target);
                        Ok(())
                    },
                );
                anyhow::ensure!(
                    seen.len() == 2 && seen.contains(&first_hwnd) && seen.contains(&second_hwnd),
                    "vsync scan invalidated {seen:?}"
                );

                let mut second_scan = 0;
                vsync.request_frames_with(
                    &worker,
                    None,
                    FrameRequestSource::NativeCallback,
                    |_| {
                        second_scan += 1;
                        Ok(())
                    },
                );
                anyhow::ensure!(
                    second_scan == 0,
                    "a coalesced request invalidated a window again"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn vsync_rechecks_the_fastest_display_when_presentable_windows_change() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;
        use windows::Win32::UI::WindowsAndMessaging::{
            SW_SHOWMINNOACTIVE, SW_SHOWNOACTIVATE, ShowWindow,
        };

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (_first, slow, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let window = platform.window_for_test(slow).unwrap();
                let registry = &window.resources.registry;
                let slow_interval = Some(Duration::from_nanos(16_666_667));
                let fast_interval = Some(Duration::from_nanos(8_333_333));
                registry.set_refresh_interval(slow, slow_interval);

                platform.clear_vsync_refresh_dirty();
                let (second, fast, _) = open_idle_vsync_window(cx, &platform, &worker).await?;
                anyhow::ensure!(platform.vsync_refresh_is_dirty(), "opening a window");
                registry.set_refresh_interval(fast, fast_interval);
                anyhow::ensure!(vsync.fastest_presentable_refresh_interval() == fast_interval);

                for (command, expected) in [
                    (SW_SHOWMINNOACTIVE, slow_interval),
                    (SW_SHOWNOACTIVATE, fast_interval),
                ] {
                    platform.clear_vsync_refresh_dirty();
                    // SAFETY: The test owns this live HWND on the calling thread.
                    unsafe {
                        let _ = ShowWindow(fast, command);
                    }
                    request_frames(&vsync, &worker);
                    anyhow::ensure!(
                        platform.vsync_refresh_is_dirty(),
                        "show command {command:?}"
                    );
                    anyhow::ensure!(vsync.fastest_presentable_refresh_interval() == expected);
                    platform.clear_vsync_refresh_dirty();
                    request_frames(&vsync, &worker);
                    anyhow::ensure!(!platform.vsync_refresh_is_dirty(), "unchanged windows");
                }

                second.update(cx, |_, window, _| window.remove_window())?;
                anyhow::ensure!(
                    platform.vsync_refresh_is_dirty(),
                    "closing a visible window"
                );
                anyhow::ensure!(vsync.fastest_presentable_refresh_interval() == slow_interval);
                Ok(())
            },
        )?
    }

    #[test]
    fn a_window_display_change_updates_the_vsync_refresh_interval() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;
        use windows::Win32::UI::WindowsAndMessaging::{SendMessageW, WM_DISPLAYCHANGE};

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (_handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let interval = vsync.fastest_presentable_refresh_interval();
                anyhow::ensure!(
                    interval.is_some(),
                    "a presentable window did not report a refresh interval"
                );
                platform.clear_vsync_refresh_dirty();
                // SAFETY: The test owns this live HWND. WM_DISPLAYCHANGE carries only scalars.
                unsafe {
                    SendMessageW(hwnd, WM_DISPLAYCHANGE, None, None);
                }
                anyhow::ensure!(
                    platform.vsync_refresh_is_dirty(),
                    "a window display change did not mark vsync refresh dirty"
                );
                anyhow::ensure!(
                    vsync.fastest_presentable_refresh_interval() == interval,
                    "the stored refresh interval changed without a monitor change"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn showing_and_restoring_a_window_wake_idle_vsync() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;
        use windows::Win32::UI::WindowsAndMessaging::{
            SW_SHOWMINNOACTIVE, SW_SHOWNA, SW_SHOWNOACTIVATE, ShowWindow,
        };

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform,
            WindowBounds::Windowed,
            None,
            async move |_, hwnd, _| {
                let show = |command| {
                    // SAFETY: The test owns this live HWND on the calling thread.
                    unsafe {
                        let _ = ShowWindow(hwnd, command);
                    }
                };
                anyhow::ensure!(!super::is_shown_and_not_minimized(hwnd));
                let shown = worker.woken_by(|| show(SW_SHOWNA));
                anyhow::ensure!(super::is_shown_and_not_minimized(hwnd));
                show(SW_SHOWMINNOACTIVE);
                anyhow::ensure!(!super::is_shown_and_not_minimized(hwnd));
                let restored = worker.woken_by(|| show(SW_SHOWNOACTIVATE));
                anyhow::ensure!(super::is_shown_and_not_minimized(hwnd));
                anyhow::ensure!(
                    shown && restored,
                    "vsync wakes: show={shown}, restore={restored}"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn an_idle_window_is_invalidated_only_when_it_needs_a_frame() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let woken = worker.woken_by(|| {
                    handle.update(cx, |_, window, _| window.refresh()).unwrap();
                });
                anyhow::ensure!(woken, "a refresh did not wake vsync");
                anyhow::ensure!(
                    request_frames(&vsync, &worker) && is_invalidated(hwnd),
                    "a refresh did not invalidate the window"
                );
                serve_vsync_until_idle(&vsync, &worker, hwnd)
            },
        )?
    }

    #[test]
    fn a_window_gets_no_frames_while_the_display_is_off_or_locked() -> anyhow::Result<()> {
        use crate::messages::WM_GPUI_PRESENTABILITY_CHANGED;
        use gpui::{WindowBounds, WindowVisibility};
        use std::rc::Rc;
        use windows::Win32::{
            System::SystemServices::{PowerMonitorDim, PowerMonitorOff, PowerMonitorOn},
            UI::WindowsAndMessaging::{DispatchMessageW, MSG, PM_REMOVE, PeekMessageW},
        };

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let visibility = async |cx: &mut gpui::AsyncWindowContext| {
                    let reported = WM_GPUI_PRESENTABILITY_CHANGED;
                    let mut message = MSG::default();
                    // SAFETY: Dispatch only the vsync scan's messages to the live test window.
                    unsafe {
                        while PeekMessageW(&mut message, Some(hwnd), reported, reported, PM_REMOVE)
                            .as_bool()
                        {
                            DispatchMessageW(&message);
                        }
                    }
                    // The window reports its visibility from the foreground queue.
                    cx.foreground_executor().spawn(async {}).await;
                    handle.update(cx, |_, window, _| window.visibility())
                };
                anyhow::ensure!(visibility(cx).await? == WindowVisibility::Visible);

                let set_display = |status| platform.broadcast_display_status_for_test(status);
                let lock = |locked| platform.notify_session_lock_for_test(locked);
                let changes: [(&str, &dyn Fn(), &dyn Fn()); 3] = [
                    ("on", &|| set_display(PowerMonitorOff), &|| {
                        set_display(PowerMonitorOn)
                    }),
                    ("dimmed", &|| set_display(PowerMonitorOff), &|| {
                        set_display(PowerMonitorDim)
                    }),
                    ("unlocked", &|| lock(true), &|| lock(false)),
                ];
                for (shown, hide, show) in changes {
                    hide();
                    handle.update(cx, |_, window, _| window.refresh())?;
                    anyhow::ensure!(
                        !request_frames(&vsync, &worker) && !is_invalidated(hwnd),
                        "a frame was requested before the display was {shown}"
                    );
                    anyhow::ensure!(visibility(cx).await? == WindowVisibility::Hidden);

                    let woken = worker.woken_by(show);
                    anyhow::ensure!(woken, "a display that is {shown} did not wake vsync");
                    anyhow::ensure!(
                        request_frames(&vsync, &worker) && is_invalidated(hwnd),
                        "no frame was requested after the display was {shown}"
                    );
                    anyhow::ensure!(visibility(cx).await? == WindowVisibility::Visible);
                    serve_vsync_until_idle(&vsync, &worker, hwnd)?;
                }
                Ok(())
            },
        )?
    }

    #[test]
    fn a_covered_window_draws_rarely_until_it_is_seen_again() -> anyhow::Result<()> {
        use super::cover::{COVER_CHECK_INTERVAL, is_opaque, tests::Cover};
        use gpui::{FrameRequestSource, WindowBounds};
        use std::{rc::Rc, time::Instant};
        use windows::Win32::UI::WindowsAndMessaging::{SendMessageW, WA_ACTIVE, WM_ACTIVATE};

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (_handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let window = platform.window_for_test(hwnd).unwrap();
                let start = Instant::now() + Duration::from_secs(10);
                // Draws the window if a scan so many milliseconds after the start asks for that.
                let draws_at = |milliseconds| {
                    let at = start + Duration::from_millis(milliseconds);
                    let active =
                        vsync.request_frames(&worker, Some(at), FrameRequestSource::LocalSchedule);
                    let invalidated = is_invalidated(hwnd);
                    paint(hwnd)?;
                    anyhow::ensure!(active == invalidated, "at {milliseconds} ms");
                    anyhow::Ok(invalidated)
                };

                window.request_vsync_frame();
                anyhow::ensure!(draws_at(0)? && !draws_at(10)?);
                window.request_vsync_frame();
                anyhow::ensure!(draws_at(20)?, "a window in view draws at once");

                let cover = Cover::new(super::visible_frame_rect(hwnd)?)?;
                window.request_vsync_frame();
                anyhow::ensure!(!draws_at(300)? && !draws_at(1019)?, "covered");
                anyhow::ensure!(worker.idle_check_interval() == COVER_CHECK_INTERVAL);
                anyhow::ensure!(draws_at(1020)?, "a second after the last frame");
                anyhow::ensure!(!draws_at(1300)?, "nothing is left to draw");
                anyhow::ensure!(worker.idle_check_interval() > COVER_CHECK_INTERVAL);

                window.request_vsync_frame();
                anyhow::ensure!(!draws_at(1400)?, "covered again");
                drop(cover);
                anyhow::ensure!(!draws_at(1599)?, "the last look was too recent");
                anyhow::ensure!(draws_at(1600)?, "the next look finds it uncovered");

                let cover = Cover::new(super::visible_frame_rect(hwnd)?)?;
                window.request_vsync_frame();
                anyhow::ensure!(!draws_at(1900)?, "covered once more");
                drop(cover);
                let woken = worker.woken_by(|| {
                    // SAFETY: The test owns this live HWND. The message carries no pointers.
                    unsafe {
                        SendMessageW(
                            hwnd,
                            WM_ACTIVATE,
                            Some(super::WPARAM(WA_ACTIVE as usize)),
                            None,
                        );
                    }
                });
                anyhow::ensure!(woken && draws_at(1901)?, "activating it doesn't wait");

                anyhow::ensure!(!is_opaque(hwnd), "GPUI windows can be transparent");
                Ok(())
            },
        )?
    }

    #[test]
    fn a_presentation_without_a_redraw_requests_one_more_frame() -> anyhow::Result<()> {
        use gpui::{RequestFrameOptions, WindowBounds};
        use std::rc::Rc;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (_handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let window = platform.window_for_test(hwnd).unwrap();
                window
                    .state
                    .callbacks
                    .request_frame
                    .with(|request_frame| {
                        // Exercise the same present-only path as sustained high-rate input
                        // without racing the input tracker's clock.
                        request_frame(RequestFrameOptions {
                            require_presentation: true,
                            ..Default::default()
                        });
                    })
                    .unwrap();
                anyhow::ensure!(
                    request_frames(&vsync, &worker) && is_invalidated(hwnd),
                    "presentation did not request a follow-up frame"
                );
                paint(hwnd)?;
                anyhow::ensure!(!request_frames(&vsync, &worker) && !is_invalidated(hwnd));
                Ok(())
            },
        )?
    }

    #[test]
    fn a_failed_invalidation_is_retried_on_the_next_vsync() -> anyhow::Result<()> {
        use gpui::{FrameRequestSource, WindowBounds};
        use std::rc::Rc;
        use windows::Win32::Foundation::E_FAIL;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                handle.update(cx, |_, window, _| window.refresh())?;
                let mut attempted = None;
                let active = vsync.request_frames_with(
                    &worker,
                    None,
                    FrameRequestSource::LocalSchedule,
                    |target| {
                        attempted = Some(target);
                        Err(E_FAIL.into())
                    },
                );
                anyhow::ensure!(active && attempted == Some(hwnd) && !is_invalidated(hwnd));
                anyhow::ensure!(
                    request_frames(&vsync, &worker) && is_invalidated(hwnd),
                    "a failed invalidation consumed the frame request"
                );
                serve_vsync_until_idle(&vsync, &worker, hwnd)
            },
        )?
    }

    struct DuringRender(std::rc::Rc<Cell<Option<Box<dyn FnOnce(&mut gpui::Window)>>>>);

    impl gpui::Render for DuringRender {
        fn render(
            &mut self,
            window: &mut gpui::Window,
            _: &mut gpui::Context<Self>,
        ) -> impl gpui::IntoElement {
            if let Some(task) = self.0.take() {
                task(window);
            }
            gpui::Empty
        }
    }

    #[test]
    fn a_forced_frame_during_a_synchronous_gpui_draw_is_retried() -> anyhow::Result<()> {
        use crate::messages::WM_GPUI_FORCE_UPDATE_WINDOW;
        use gpui::{AppContext, WindowBounds};
        use std::rc::Rc;
        use windows::Win32::{Foundation::WPARAM, UI::WindowsAndMessaging::SendMessageW};

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let task = Rc::new(Cell::new(None));
                let view = DuringRender(task.clone());
                let (outer, _, _) =
                    open_idle_vsync_window_with(cx, &platform, &worker, move || view).await?;
                let pending = Rc::new(Cell::new(None));
                let view = DuringRender(pending.clone());
                let (_inner, hwnd, vsync) =
                    open_idle_vsync_window_with(cx, &platform, &worker, move || view).await?;
                let window = platform.window_for_test(hwnd).unwrap();
                let validation = WPARAM(window.resources.validation_number);
                let rendered = Rc::new(Cell::new(false));
                pending.set(Some(Box::new({
                    let rendered = rendered.clone();
                    move |_| rendered.set(true)
                })));
                task.set(Some(Box::new(move |_| {
                    // SAFETY: The test owns this live HWND. The recovery redraw carries no pointers.
                    unsafe {
                        SendMessageW(hwnd, WM_GPUI_FORCE_UPDATE_WINDOW, Some(validation), None);
                    }
                })));
                // A synchronous GPUI draw, unlike WM_PAINT, does not hold DrawCoordinator.
                cx.update_window(outer.into(), |_, window, cx| window.draw(cx).clear(cx))?;
                anyhow::ensure!(task.take().is_none() && !rendered.get());
                anyhow::ensure!(
                    request_frames(&vsync, &worker) && is_invalidated(hwnd),
                    "GPUI deferred the forced redraw without requesting another frame"
                );
                paint(hwnd)?;
                anyhow::ensure!(rendered.get(), "the deferred redraw never ran");
                Ok(())
            },
        )?
    }

    #[test]
    fn a_vsync_invalidation_during_a_frame_survives_it() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let task = Rc::new(Cell::new(None));
                let view = DuringRender(task.clone());
                let (handle, hwnd, vsync) =
                    open_idle_vsync_window_with(cx, &platform, &worker, move || view).await?;
                // The vsync worker can scan while the UI thread draws a frame
                // that has already asked for the next one.
                task.set(Some(Box::new({
                    let vsync = vsync.clone();
                    let worker = worker.clone();
                    move |window: &mut gpui::Window| {
                        window.on_next_frame(|_, _| {});
                        request_frames(&vsync, &worker);
                    }
                })));
                handle.update(cx, |_, window, _| window.refresh())?;
                anyhow::ensure!(request_frames(&vsync, &worker));
                paint(hwnd)?;
                anyhow::ensure!(task.take().is_none(), "the frame did not render the view");
                anyhow::ensure!(
                    is_invalidated(hwnd),
                    "the frame cleared an invalidation made while it was drawing"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn a_deferred_draw_is_retried_on_the_next_vsync() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;
        use windows::Win32::Graphics::Gdi::InvalidateRect;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (_handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let window = platform.window_for_test(hwnd).unwrap();
                let drawing = window.resources.draw_coordinator.try_begin_draw().unwrap();
                // SAFETY: The test owns this live HWND on the calling thread.
                unsafe { InvalidateRect(Some(hwnd), None, false) }.ok()?;
                let woken = worker.woken_by(|| paint(hwnd).unwrap());
                drop(drawing);
                anyhow::ensure!(woken, "a deferred draw did not wake vsync");
                anyhow::ensure!(
                    !is_invalidated(hwnd),
                    "a deferred draw left the window invalid"
                );
                anyhow::ensure!(
                    request_frames(&vsync, &worker) && is_invalidated(hwnd),
                    "a deferred draw was not retried"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn a_reentrant_paint_during_app_update_keeps_next_frame_callbacks_and_retries_on_vsync()
    -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::{cell::Cell, rc::Rc};

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let callback_ran = Rc::new(Cell::new(false));
                let woken = handle.update(cx, {
                    let callback_ran = callback_ran.clone();
                    let vsync = vsync.clone();
                    let worker = worker.clone();
                    move |_, window, _| -> anyhow::Result<bool> {
                        window.on_next_frame({
                            let callback_ran = callback_ran.clone();
                            move |window, _| {
                                callback_ran.set(true);
                                window.refresh();
                            }
                        });
                        // The vsync worker consumes the pending request and invalidates the HWND
                        // while App is still mutably borrowed; a nested Win32/COM message pump
                        // then dispatches WM_PAINT synchronously before the outer update unwinds.
                        anyhow::ensure!(
                            request_frames(&vsync, &worker) && is_invalidated(hwnd),
                            "on_next_frame did not schedule a vsync invalidation"
                        );
                        let woken = worker.woken_by(|| paint(hwnd).unwrap());
                        anyhow::ensure!(
                            !is_invalidated(hwnd),
                            "a re-entrant paint left the window invalid"
                        );
                        anyhow::ensure!(
                            !callback_ran.get(),
                            "a re-entrant paint ran callbacks while App was borrowed"
                        );
                        Ok(woken)
                    }
                })??;
                anyhow::ensure!(woken, "a re-entrant paint did not wake vsync");
                anyhow::ensure!(
                    request_frames(&vsync, &worker) && is_invalidated(hwnd),
                    "a deferred paint during App borrow was not retried on vsync"
                );
                paint(hwnd)?;
                anyhow::ensure!(
                    callback_ran.get(),
                    "next-frame callback was dropped by the re-entrant paint"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn a_sent_message_does_not_delay_an_overdue_frame() -> anyhow::Result<()> {
        use crate::wrapper::SafeHwnd;
        use gpui::WindowBounds;
        use std::{rc::Rc, time::Duration};
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            Graphics::Gdi::InvalidateRect,
            UI::WindowsAndMessaging::{PostMessageW, SendNotifyMessageW, WM_NULL},
        };

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (_handle, hwnd, _) = open_idle_vsync_window(cx, &platform, &worker).await?;
                // Keep a posted message ahead of the paint in the ordinary queue.
                // SAFETY: The test owns this window. WM_NULL carries no data.
                unsafe {
                    InvalidateRect(Some(hwnd), None, false).ok()?;
                    PostMessageW(Some(hwnd), WM_NULL, WPARAM(0), LPARAM(0))?;
                }
                // Queue a sent message without pumping the UI thread. SendNotifyMessageW
                // returns without waiting for the receiving thread to dispatch it.
                let target = SafeHwnd::from(hwnd);
                let sent = cx.background_executor().spawn(async move {
                    // SAFETY: The test keeps the window alive until dispatch completes.
                    unsafe { SendNotifyMessageW(target.as_raw(), WM_NULL, WPARAM(0), LPARAM(0)) }
                });
                futures::executor::block_on(sent)?;
                platform.dispatch_next_message_for_test(Duration::ZERO);
                anyhow::ensure!(!is_invalidated(hwnd), "the overdue paint is still pending");
                Ok(())
            },
        )?
    }

    #[test]
    fn frames_take_turns_with_mouse_moves() -> anyhow::Result<()> {
        use std::time::Duration;
        use windows::Win32::UI::WindowsAndMessaging::{WM_MOUSEMOVE, WM_MOUSEWHEEL};

        with_due_frames(|post, dispatch| {
            post(WM_MOUSEMOVE);
            let moves = dispatch(6, Duration::MAX);
            post(WM_MOUSEWHEEL);
            post(WM_MOUSEWHEEL);
            let wheel = dispatch(5, Duration::MAX);
            anyhow::ensure!(moves == "mfmfmf", "moves held back frames: {moves}");
            anyhow::ensure!(wheel == "mwwfm", "a frame held back the wheel: {wheel}");
            Ok(())
        })
    }

    #[test]
    fn other_messages_hold_back_a_frame_only_until_it_is_overdue() -> anyhow::Result<()> {
        use std::time::{Duration, Instant};
        use windows::Win32::UI::WindowsAndMessaging::WM_MOUSEWHEEL;

        with_due_frames(|post, dispatch| {
            for _ in 0..3 {
                post(WM_MOUSEWHEEL);
            }
            let waiting = dispatch(1, Duration::MAX);
            let waited = Instant::now();
            let overdue = dispatch(1, Duration::ZERO);
            let drawn = dispatch(1, waited.elapsed());
            anyhow::ensure!(waiting == "w", "a frame did not wait: {waiting}");
            anyhow::ensure!(overdue == "f", "an overdue frame was held back: {overdue}");
            anyhow::ensure!(drawn == "w", "the next frame was overdue at once: {drawn}");
            Ok(())
        })
    }

    #[test]
    fn a_touchpad_interaction_requests_frames_until_it_ends() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;
        use windows::Win32::Graphics::DirectManipulation::{
            DIRECTMANIPULATION_INTERACTION_BEGIN, DIRECTMANIPULATION_INTERACTION_END,
            IDirectManipulationViewport2,
        };

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (_handle, hwnd, vsync) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let window = platform.window_for_test(hwnd).unwrap();
                let handler = window.state.direct_manipulation.new_interaction_handler();
                // Direct Manipulation calls the handler like this on the UI
                // thread when a touchpad gesture begins and ends.
                let interact = |interaction| {
                    // SAFETY: The handler and its window are live on this thread.
                    unsafe {
                        handler.OnInteraction(None::<&IDirectManipulationViewport2>, interaction)
                    }
                };
                interact(DIRECTMANIPULATION_INTERACTION_BEGIN)?;
                anyhow::ensure!(
                    is_invalidated(hwnd),
                    "a beginning interaction did not request a paint"
                );
                for _ in 0..3 {
                    paint(hwnd)?;
                    anyhow::ensure!(
                        request_frames(&vsync, &worker) && is_invalidated(hwnd),
                        "a running interaction stopped requesting frames"
                    );
                }
                interact(DIRECTMANIPULATION_INTERACTION_END)?;
                paint(hwnd)?;
                anyhow::ensure!(
                    !request_frames(&vsync, &worker) && !is_invalidated(hwnd),
                    "an ended interaction kept requesting frames"
                );
                Ok(())
            },
        )?
    }

    pub(crate) fn private_desktop() -> anyhow::Result<impl Drop> {
        use windows::Win32::System::{
            StationsAndDesktops::{CreateDesktopW, GetThreadDesktop, HDESK, SetThreadDesktop},
            Threading::GetCurrentThreadId,
        };
        use windows::core::HSTRING;

        struct Desktop {
            previous: HDESK,
            _desktop: super::Owned<HDESK>,
        }

        impl Drop for Desktop {
            fn drop(&mut self) {
                // SAFETY: Detach this thread before closing its temporary desktop.
                let _ = unsafe { SetThreadDesktop(self.previous) };
            }
        }

        let name = HSTRING::from(format!("gpui-test-{}", rand::random::<u64>()));
        // SAFETY: Attach only this test thread before creating any windows. Never
        // switch the input desktop. The handle stays alive throughout the test.
        unsafe {
            let previous = GetThreadDesktop(GetCurrentThreadId())?;
            let desktop = super::Owned::new(CreateDesktopW(
                &name,
                None,
                None,
                Default::default(),
                super::GENERIC_ALL.0,
                None,
            )?);
            SetThreadDesktop(*desktop)?;
            Ok(Desktop {
                previous,
                _desktop: desktop,
            })
        }
    }

    #[test]
    fn window_stack_tracks_native_order_and_teardown() -> anyhow::Result<()> {
        use super::{
            DestroyWindow, HWND_TOP, SW_SHOWNA, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE,
            SetWindowPos, ShowWindow,
        };
        use gpui::{AppContext, Empty, Platform, WindowBounds, WindowOptions};
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        anyhow::ensure!(platform.window_stack() == Some(vec![]));
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, first, _| {
                let older = cx.window_handle();
                let newer = cx
                    .open_window(
                        WindowOptions {
                            show: false,
                            ..Default::default()
                        },
                        |_, cx| cx.new(|_| Empty),
                    )
                    .await?;
                let second = newer.update(cx, |_, window, _| window_hwnd(window))?;
                let newer = platform.window_for_test(second).unwrap().handle;
                anyhow::ensure!(cx.update(|_, cx| cx.window_stack())? == Some(vec![]));
                // SAFETY: Both HWNDs belong to this thread on its private desktop.
                unsafe {
                    let _ = ShowWindow(first, SW_SHOWNA);
                    let _ = ShowWindow(second, SW_SHOWNA);
                    let flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE;
                    SetWindowPos(second, Some(HWND_TOP), 0, 0, 0, 0, flags)?;
                    anyhow::ensure!(platform.window_stack() == Some(vec![newer, older]));
                    SetWindowPos(first, Some(HWND_TOP), 0, 0, 0, 0, flags)?;
                    anyhow::ensure!(platform.window_stack() == Some(vec![older, newer]));
                    DestroyWindow(first)?;
                }
                anyhow::ensure!(platform.window_stack() == Some(vec![newer]));
                Ok(())
            },
        )?
    }

    fn minimized_after_pending_shows(hwnd: super::HWND) -> bool {
        // SAFETY: Process pending internal ShowWindowAsync work on the test's HWND
        // without consuming posted executor wakes or entering the GPUI message loop.
        unsafe {
            let _ = super::PeekMessageW(
                &mut super::MSG::default(),
                Some(hwnd),
                super::WM_APP,
                super::WM_APP,
                super::PM_NOREMOVE,
            );
            super::IsIconic(hwnd).as_bool()
        }
    }

    #[test]
    fn app_activation_restores_only_an_eligible_window() -> anyhow::Result<()> {
        use super::{
            EnableWindow, GetForegroundWindow, IsWindowVisible, SW_SHOWMINNOACTIVE, ShowWindow,
        };
        use gpui::{Platform, WindowBounds};
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        platform.activate(false);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                cx.update(|_, cx| cx.activate(true))?;
                cx.foreground_executor().spawn(async {}).await;
                // SAFETY: This test thread owns the HWND on a private desktop.
                unsafe {
                    anyhow::ensure!(!IsWindowVisible(hwnd).as_bool());
                    let _ = ShowWindow(hwnd, SW_SHOWMINNOACTIVE);
                    let _ = EnableWindow(hwnd, false);
                }
                anyhow::ensure!(platform.window_stack() == Some(vec![cx.window_handle()]));
                cx.update(|_, cx| cx.activate(false))?;
                cx.foreground_executor().spawn(async {}).await;
                anyhow::ensure!(minimized_after_pending_shows(hwnd));
                // SAFETY: The same HWND is live and disabled.
                unsafe {
                    let _ = EnableWindow(hwnd, true);
                }
                cx.update(|_, cx| cx.activate(false))?;
                // SAFETY: Simulate a modal owner becoming disabled after selection.
                unsafe {
                    let _ = EnableWindow(hwnd, false);
                }
                cx.foreground_executor().spawn(async {}).await;
                anyhow::ensure!(minimized_after_pending_shows(hwnd));
                // SAFETY: The same HWND remains live on this thread.
                unsafe {
                    let _ = EnableWindow(hwnd, true);
                }
                cx.update(|_, cx| cx.activate(true))?;
                cx.foreground_executor().spawn(async {}).await;
                anyhow::ensure!(!minimized_after_pending_shows(hwnd));
                // SAFETY: Windows denies foreground access on the non-input desktop.
                anyhow::ensure!(unsafe { GetForegroundWindow() } != hwnd);
                Ok(())
            },
        )?
    }

    async fn open_hidden(
        cx: &mut gpui::AsyncWindowContext,
        kind: gpui::WindowKind,
    ) -> anyhow::Result<super::HWND> {
        use gpui::{AppContext, Empty, WindowOptions};

        let options = WindowOptions {
            show: false,
            kind,
            ..Default::default()
        };
        let handle = cx.open_window(options, |_, cx| cx.new(|_| Empty)).await?;
        handle.update(cx, |_, window, _| window_hwnd(window))
    }

    async fn open_on_private_desktop(
        cx: &mut gpui::AsyncWindowContext,
        kind: gpui::WindowKind,
    ) -> anyhow::Result<super::HWND> {
        let hwnd = open_hidden(cx, kind).await?;
        // SAFETY: Show only the test's own HWND on a private desktop.
        unsafe {
            let _ = super::ShowWindow(hwnd, super::SW_SHOWNA);
        }
        Ok(hwnd)
    }

    /// Disables the owner and opens a window on it that GPUI doesn't know, as a file dialog or a
    /// message box does. The dialog shows a tooltip.
    fn open_native_dialog(owner: super::HWND) -> windows_core::Result<super::HWND> {
        use super::{
            CreateWindowExW, EnableWindow, SetActiveWindow, WS_CAPTION, WS_EX_NOACTIVATE,
            WS_EX_TOPMOST, WS_POPUP, WS_VISIBLE,
        };
        use windows::core::w;

        let create = |ex_style, style, owner| {
            let (class, title) = (w!("STATIC"), w!("native"));
            let style = style | WS_POPUP | WS_VISIBLE;
            let (width, height) = (200, 100);
            // SAFETY: The class is a system class and the owner is live on this thread.
            unsafe {
                CreateWindowExW(
                    ex_style,
                    class,
                    title,
                    style,
                    0,
                    0,
                    width,
                    height,
                    Some(owner),
                    None,
                    None,
                    None,
                )
            }
        };
        // SAFETY: Both windows are live on this thread.
        unsafe {
            let _ = EnableWindow(owner, false);
            let dialog = create(Default::default(), WS_CAPTION, owner)?;
            create(WS_EX_NOACTIVATE | WS_EX_TOPMOST, Default::default(), dialog)?;
            let _ = SetActiveWindow(dialog);
            Ok(dialog)
        }
    }

    fn close_native_dialog(dialog: super::HWND, owner: super::HWND) -> windows_core::Result<()> {
        // SAFETY: Both windows are live on this thread. The tooltip goes with the dialog.
        unsafe {
            let _ = super::EnableWindow(owner, true);
            super::DestroyWindow(dialog)
        }
    }

    #[test]
    fn activation_brings_back_a_minimized_window_with_its_dialog() -> anyhow::Result<()> {
        use super::{
            DestroyWindow, GetActiveWindow, IsWindowEnabled, IsWindowVisible, SW_SHOWMINNOACTIVE,
            SW_SHOWNA, SetActiveWindow, ShowWindow,
        };
        use gpui::{WindowBounds, WindowKind};

        let _desktop = private_desktop()?;
        inspect_window(WindowBounds::Windowed, None, async move |cx, owner, _| {
            // Use up the first show.
            update_and_wait(cx, |window| window.activate_window()).await;
            minimized_after_pending_shows(owner);
            // Such as a notification, which stays when the owner is minimized.
            open_on_private_desktop(cx, WindowKind::PopUp).await?;
            for native in [false, true] {
                // SAFETY: The owner belongs to this thread on a private desktop.
                unsafe {
                    let _ = ShowWindow(owner, SW_SHOWNA);
                    let _ = SetActiveWindow(owner);
                }
                let dialog = if native {
                    open_native_dialog(owner)?
                } else {
                    open_on_private_desktop(cx, WindowKind::Dialog).await?
                };
                for whole_app in [false, true] {
                    // SAFETY: Both HWNDs are live on this thread.
                    unsafe {
                        let _ = ShowWindow(owner, SW_SHOWMINNOACTIVE);
                    }
                    anyhow::ensure!(minimized_after_pending_shows(owner));
                    // SAFETY: Both HWNDs are live on this thread.
                    unsafe {
                        anyhow::ensure!(!IsWindowEnabled(owner).as_bool());
                        anyhow::ensure!(!IsWindowVisible(dialog).as_bool());
                    }
                    cx.update(|window, cx| {
                        if whole_app {
                            cx.activate(true);
                        } else {
                            window.activate_window();
                        }
                    })?;
                    cx.foreground_executor().spawn(async {}).await;
                    let case = format!("native dialog: {native}, whole app: {whole_app}");
                    anyhow::ensure!(!minimized_after_pending_shows(owner), "{case}");
                    // SAFETY: Both HWNDs are live on this thread.
                    unsafe {
                        anyhow::ensure!(IsWindowVisible(dialog).as_bool(), "{case}");
                        anyhow::ensure!(!IsWindowEnabled(owner).as_bool(), "{case}");
                        anyhow::ensure!(GetActiveWindow() == dialog, "{case}");
                    }
                }
                if native {
                    close_native_dialog(dialog, owner)?;
                    continue;
                }
                // A dialog of the app has a button to minimize it.
                // SAFETY: The dialog is live on this thread.
                unsafe {
                    let _ = ShowWindow(dialog, SW_SHOWMINNOACTIVE);
                }
                anyhow::ensure!(minimized_after_pending_shows(dialog));
                cx.update(|window, _| window.activate_window())?;
                cx.foreground_executor().spawn(async {}).await;
                anyhow::ensure!(!minimized_after_pending_shows(dialog));
                // SAFETY: The dialog is live on this thread.
                unsafe {
                    anyhow::ensure!(GetActiveWindow() == dialog, "after it was minimized");
                    DestroyWindow(dialog)?;
                }
            }
            Ok(())
        })?
    }

    #[test]
    fn a_window_finds_its_own_native_dialog() -> anyhow::Result<()> {
        use super::{
            DestroyWindow, GetActiveWindow, SW_SHOWMINNOACTIVE, SW_SHOWNA, SetActiveWindow,
            ShowWindow,
        };
        use gpui::{WindowBounds, WindowKind};

        let _desktop = private_desktop()?;
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, main, _| {
                // SAFETY: The window belongs to this thread on a private desktop.
                unsafe {
                    let _ = ShowWindow(main, SW_SHOWNA);
                    let _ = SetActiveWindow(main);
                }
                let settings = open_on_private_desktop(cx, WindowKind::Floating).await?;
                let dialog = open_native_dialog(settings)?;
                // The user can go back to the main window, which the dialog doesn't block.
                // SAFETY: The window is live on this thread.
                unsafe {
                    let _ = SetActiveWindow(main);
                }
                let settings_window = platform.window_for_test(settings).unwrap();
                settings_window.activate(super::Activation::Window);
                cx.foreground_executor().spawn(async {}).await;
                // SAFETY: GetActiveWindow only queries the state of this thread.
                anyhow::ensure!(unsafe { GetActiveWindow() } == dialog);
                close_native_dialog(dialog, settings)?;

                // The settings aren't the dialog of the main window, even if they are in front.
                let dialog = open_native_dialog(main)?;
                for minimized in [false, true] {
                    // SAFETY: Both windows are live on this thread.
                    unsafe {
                        let _ = SetActiveWindow(settings);
                        if minimized {
                            let _ = ShowWindow(main, SW_SHOWMINNOACTIVE);
                        }
                    }
                    anyhow::ensure!(minimized_after_pending_shows(main) == minimized);
                    let main_window = platform.window_for_test(main).unwrap();
                    main_window.activate(super::Activation::Window);
                    cx.foreground_executor().spawn(async {}).await;
                    anyhow::ensure!(!minimized_after_pending_shows(main));
                    // SAFETY: GetActiveWindow only queries the state of this thread.
                    let active = unsafe { GetActiveWindow() };
                    anyhow::ensure!(active == dialog, "minimized: {minimized}");
                }
                close_native_dialog(dialog, main)?;

                // Another dialog that closes doesn't take the focus from the native one.
                // SAFETY: The window is live on this thread.
                unsafe {
                    let _ = SetActiveWindow(main);
                }
                let first = open_on_private_desktop(cx, WindowKind::Dialog).await?;
                let second = open_on_private_desktop(cx, WindowKind::Dialog).await?;
                let dialog = open_native_dialog(second)?;
                // SAFETY: Each window is destroyed once, on its own thread.
                unsafe {
                    DestroyWindow(first)?;
                    anyhow::ensure!(GetActiveWindow() == dialog, "after the first one closed");
                    close_native_dialog(dialog, second)?;
                    DestroyWindow(second)?;
                }
                Ok(())
            },
        )?
    }

    #[test]
    fn activation_finds_the_dialog_in_front() -> anyhow::Result<()> {
        use super::{GetActiveWindow, SW_SHOWMINNOACTIVE, SW_SHOWNA, SetActiveWindow, ShowWindow};
        use gpui::{WindowBounds, WindowKind};

        let _desktop = private_desktop()?;
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, main, _| {
                let other = open_on_private_desktop(cx, WindowKind::Normal).await?;
                // SAFETY: The window belongs to this thread on a private desktop.
                unsafe {
                    let _ = ShowWindow(main, SW_SHOWNA);
                    let _ = SetActiveWindow(main);
                }
                // The app shows this dialog later.
                open_hidden(cx, WindowKind::Dialog).await?;
                let main_window = platform.window_for_test(main).unwrap();
                let target = main_window.resources.registry.activation_target(None);
                anyhow::ensure!(target.map(|window| window.hwnd) == Some(other));

                // The main window stays active, so it owns both dialogs.
                open_on_private_desktop(cx, WindowKind::Dialog).await?;
                let front = open_on_private_desktop(cx, WindowKind::Dialog).await?;
                // SAFETY: The window is live on this thread.
                unsafe {
                    let _ = SetActiveWindow(front);
                }
                main_window.activate(super::Activation::Window);
                cx.foreground_executor().spawn(async {}).await;
                // SAFETY: GetActiveWindow only queries the state of this thread.
                anyhow::ensure!(unsafe { GetActiveWindow() } == front);

                // While the main window is minimized, the dialogs that it shows are hidden, too.
                // SAFETY: The window is live on this thread.
                unsafe {
                    let _ = SetActiveWindow(main);
                }
                open_hidden(cx, WindowKind::Dialog).await?;
                // SAFETY: As above.
                unsafe {
                    let _ = ShowWindow(main, SW_SHOWMINNOACTIVE);
                }
                anyhow::ensure!(minimized_after_pending_shows(main));
                main_window.activate(super::Activation::Window);
                cx.foreground_executor().spawn(async {}).await;
                // SAFETY: GetActiveWindow only queries the state of this thread.
                let active = unsafe { GetActiveWindow() };
                anyhow::ensure!(active == front, "after the window was minimized");
                Ok(())
            },
        )?
    }

    #[test]
    fn floating_window_follows_its_owner_without_becoming_topmost() -> anyhow::Result<()> {
        use super::{
            DestroyWindow, GW_OWNER, GWL_EXSTYLE, GetWindow, IsWindowEnabled, IsWindowVisible,
            SW_MINIMIZE, SW_RESTORE, SW_SHOWNA, SetActiveWindow, ShowWindow, WINDOW_EX_STYLE,
            WS_EX_TOPMOST, get_window_long,
        };
        use gpui::{Platform, WindowBounds, WindowKind};
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, owner, _| {
                anyhow::ensure!(platform.active_window().is_none());
                let standalone = open_on_private_desktop(cx, WindowKind::Floating).await?;
                // SAFETY: Both HWNDs belong to this test thread on a private desktop.
                unsafe {
                    anyhow::ensure!(GetWindow(standalone, GW_OWNER).is_err());
                    let _ = ShowWindow(owner, SW_SHOWNA);
                    let _ = SetActiveWindow(owner);
                }
                let floating = open_on_private_desktop(cx, WindowKind::Floating).await?;
                let style = WINDOW_EX_STYLE(get_window_long(floating, GWL_EXSTYLE) as u32);
                anyhow::ensure!(!style.contains(WS_EX_TOPMOST));
                let (handle, weak) = {
                    let inner = platform.window_for_test(floating).unwrap();
                    (inner.handle, Rc::downgrade(&inner))
                };
                // SAFETY: All HWNDs are live on this thread until owner destruction.
                unsafe {
                    anyhow::ensure!(GetWindow(floating, GW_OWNER).ok() == Some(owner));
                    anyhow::ensure!(IsWindowEnabled(owner).as_bool());
                    let _ = SetActiveWindow(floating);
                    anyhow::ensure!(platform.active_window() == Some(handle));
                    let _ = SetActiveWindow(owner);
                    anyhow::ensure!(platform.active_window() == Some(cx.window_handle()));
                    anyhow::ensure!(platform.window_stack().unwrap()[0] == handle);
                    let _ = ShowWindow(owner, SW_MINIMIZE);
                    anyhow::ensure!(!IsWindowVisible(floating).as_bool());
                    let _ = ShowWindow(owner, SW_RESTORE);
                    anyhow::ensure!(IsWindowVisible(floating).as_bool());
                    DestroyWindow(owner)?;
                }
                anyhow::ensure!(platform.window_for_test(floating).is_none());
                anyhow::ensure!(platform.window_for_test(standalone).is_some());
                cx.foreground_executor().spawn(async {}).await;
                anyhow::ensure!(weak.upgrade().is_none());
                Ok(())
            },
        )?
    }

    #[test]
    fn closing_a_floating_window_respects_nested_modal_dialogs() -> anyhow::Result<()> {
        use super::{
            DestroyWindow, GW_OWNER, GetWindow, IsWindowEnabled, SW_SHOWNA, SetActiveWindow,
            ShowWindow,
        };
        use gpui::{WindowBounds, WindowKind};

        let _desktop = private_desktop()?;
        inspect_window(WindowBounds::Windowed, None, async move |cx, owner, _| {
            // SAFETY: The owner belongs to this thread on a private desktop.
            unsafe {
                let _ = ShowWindow(owner, SW_SHOWNA);
                let _ = SetActiveWindow(owner);
            }
            let floating = open_on_private_desktop(cx, WindowKind::Floating).await?;
            let dialog = open_on_private_desktop(cx, WindowKind::Dialog).await?;
            // SAFETY: Activate the first dialog so it owns the second.
            unsafe {
                let _ = SetActiveWindow(dialog);
            }
            let nested = open_on_private_desktop(cx, WindowKind::Dialog).await?;
            // SAFETY: Destroy each test HWND once, on its owning thread.
            unsafe {
                anyhow::ensure!(GetWindow(floating, GW_OWNER).ok() == Some(owner));
                DestroyWindow(floating)?;
                anyhow::ensure!(!IsWindowEnabled(owner).as_bool());
                anyhow::ensure!(!IsWindowEnabled(dialog).as_bool());
                DestroyWindow(nested)?;
                anyhow::ensure!(IsWindowEnabled(dialog).as_bool());
                anyhow::ensure!(!IsWindowEnabled(owner).as_bool());
                DestroyWindow(dialog)?;
                anyhow::ensure!(IsWindowEnabled(owner).as_bool());
            }
            Ok(())
        })?
    }

    #[test]
    fn owner_stays_disabled_until_its_last_modal_dialog_closes() -> anyhow::Result<()> {
        use super::{DestroyWindow, IsWindowEnabled, SW_SHOWNA, SetActiveWindow, ShowWindow};
        use gpui::{WindowBounds, WindowKind};
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, owner, _| {
                let registry = platform
                    .window_for_test(owner)
                    .unwrap()
                    .resources
                    .registry
                    .clone();
                for close_first_opened in [true, false] {
                    // SAFETY: The owner belongs to this thread on a private desktop.
                    unsafe {
                        let _ = ShowWindow(owner, SW_SHOWNA);
                        let _ = SetActiveWindow(owner);
                    }
                    // Showing a dialog without activating it leaves the owner
                    // active, so both dialogs get the same owner.
                    let first = open_on_private_desktop(cx, WindowKind::Dialog).await?;
                    let second = open_on_private_desktop(cx, WindowKind::Dialog).await?;
                    let (closed, open) = if close_first_opened {
                        (first, second)
                    } else {
                        (second, first)
                    };
                    let target = || {
                        registry
                            .activation_target(registry.get(owner))
                            .map(|window| window.hwnd)
                    };
                    // SAFETY: Destroy each test HWND once, on its owning thread.
                    unsafe {
                        anyhow::ensure!(!IsWindowEnabled(owner).as_bool());
                        DestroyWindow(closed)?;
                        anyhow::ensure!(
                            !IsWindowEnabled(owner).as_bool(),
                            "the owner accepts input behind an open modal dialog"
                        );
                        anyhow::ensure!(target() == Some(open));
                        DestroyWindow(open)?;
                        anyhow::ensure!(IsWindowEnabled(owner).as_bool());
                        anyhow::ensure!(target() == Some(owner));
                    }
                }
                Ok(())
            },
        )?
    }

    #[test]
    fn dialogs_outlive_the_pop_up_that_opened_them() -> anyhow::Result<()> {
        use super::{
            GW_OWNER, GetWindow, IsWindow, IsWindowEnabled, SW_SHOWNA, SetActiveWindow, ShowWindow,
        };
        use crate::dialog::show_dialog;
        use gpui::{AppContext, Empty, Platform, WindowBounds, WindowKind, WindowOptions};
        use std::rc::Rc;
        use windows::Win32::Graphics::Dwm::{DWMWA_CLOAK, DwmSetWindowAttribute};

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, main, _| {
                // SAFETY: The window belongs to this thread on a private desktop.
                let _ = unsafe { ShowWindow(main, SW_SHOWNA) };
                for close_in_same_update in [false, true] {
                    let popup = open_on_private_desktop(cx, WindowKind::PopUp).await?;
                    // SAFETY: As above.
                    let _ = unsafe { SetActiveWindow(popup) };
                    let handle = platform.window_for_test(popup).unwrap().handle;
                    anyhow::ensure!(platform.active_window() == Some(handle));

                    let (native, dialog) = handle.update(cx, |_, window, cx| {
                        let owner = platform.dialog_owner();
                        let native = show_dialog(owner, cx.foreground_executor(), |_| Ok(()));
                        let options = WindowOptions {
                            show: false,
                            kind: WindowKind::Dialog,
                            ..Default::default()
                        };
                        let dialog = cx.open_window(options, |_, cx| cx.new(|_| Empty));
                        if close_in_same_update {
                            window.remove_window();
                        }
                        (native, dialog)
                    })?;
                    let dialog = dialog.await?;
                    if !close_in_same_update {
                        handle.update(cx, |_, window, _| window.remove_window())?;
                    }
                    // SAFETY: IsWindow accepts any handle.
                    while unsafe { IsWindow(Some(popup)) }.as_bool() {
                        cx.foreground_executor().spawn(async {}).await;
                    }

                    let hwnd = dialog
                        .update(cx, |_, window, _| window_hwnd(window))
                        .context("the dialog closed with the pop-up")?;
                    // SAFETY: Both windows belong to this thread and are open.
                    unsafe {
                        anyhow::ensure!(GetWindow(hwnd, GW_OWNER)? == main);
                        anyhow::ensure!(!IsWindowEnabled(main).as_bool());
                    }
                    native
                        .await
                        .context("the native dialog closed with the pop-up")??;

                    // The dialog above is hidden, but it keeps the window behind the pop-up
                    // disabled.
                    let popup = open_on_private_desktop(cx, WindowKind::PopUp).await?;
                    let front = open_on_private_desktop(cx, WindowKind::Normal).await?;
                    let cloak = 1i32;
                    // SAFETY: The windows belong to this thread and `cloak` outlives the call.
                    unsafe {
                        DwmSetWindowAttribute(
                            front,
                            DWMWA_CLOAK,
                            (&raw const cloak).cast(),
                            size_of_val(&cloak) as u32,
                        )?;
                        let _ = SetActiveWindow(popup);
                    }
                    let owner = platform.dialog_owner();
                    let main_owner = platform.window_for_test(main).unwrap().dialog_owner.clone();
                    anyhow::ensure!(owner.is_some_and(|owner| Rc::ptr_eq(&owner, &main_owner)));

                    dialog.update(cx, |_, window, _| window.remove_window())?;
                    for hwnd in [popup, front] {
                        let handle = platform.window_for_test(hwnd).unwrap().handle;
                        handle.update(cx, |_, window, _| window.remove_window())?;
                    }
                    for hwnd in [hwnd, popup, front] {
                        // SAFETY: As above.
                        while unsafe { IsWindow(Some(hwnd)) }.as_bool() {
                            cx.foreground_executor().spawn(async {}).await;
                        }
                    }
                }
                Ok(())
            },
        )?
    }

    #[test]
    fn owner_stays_enabled_when_a_modal_dialog_fails_to_open() -> anyhow::Result<()> {
        use super::{IsWindowEnabled, SW_SHOWNA, SetActiveWindow, ShowWindow};
        use crate::graphics::WindowGraphics;
        use gpui::{WindowBounds, WindowKind, WindowParams};
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |_, owner, bounds| {
                let window = platform.window_for_test(owner).unwrap();
                // SAFETY: The owner belongs to this thread on a private desktop.
                unsafe {
                    let _ = ShowWindow(owner, SW_SHOWNA);
                    let _ = SetActiveWindow(owner);
                }
                let params = WindowParams {
                    window_bounds: WindowBounds::Windowed(bounds),
                    titlebar: None,
                    kind: WindowKind::Dialog,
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
                let open = |graphics| {
                    window
                        .resources
                        .create_window(window.handle, &params, graphics)
                };
                // SAFETY: These calls only query and destroy windows of this thread.
                unsafe {
                    anyhow::ensure!(open(WindowGraphics::Unavailable).is_err());
                    anyhow::ensure!(
                        IsWindowEnabled(owner).as_bool(),
                        "the owner stays blocked by a dialog that never opened"
                    );
                    let dialog = open(WindowGraphics::Unrendered)?;
                    anyhow::ensure!(dialog.modal_owner == Some(owner));
                    anyhow::ensure!(!IsWindowEnabled(owner).as_bool());
                    super::DestroyWindow(dialog.hwnd)?;
                    anyhow::ensure!(IsWindowEnabled(owner).as_bool());
                }
                Ok(())
            },
        )?
    }

    #[test]
    fn app_activation_prefers_the_active_window_or_its_modal_dialog() -> anyhow::Result<()> {
        use super::{IsWindowEnabled, SW_HIDE, SW_SHOWNA, SetActiveWindow, ShowWindow};
        use gpui::{Platform, WindowBounds, WindowKind};
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let owner = platform.window_for_test(hwnd).unwrap();
                let registry = &owner.resources.registry;
                // SAFETY: The owner belongs to this UI thread on a private desktop.
                unsafe {
                    let _ = ShowWindow(hwnd, SW_SHOWNA);
                    let _ = SetActiveWindow(hwnd);
                }
                let popup = open_on_private_desktop(cx, WindowKind::PopUp).await?;
                let popup_window = registry.get(popup).unwrap();
                let popup = popup_window.handle;
                anyhow::ensure!(platform.active_window() == Some(owner.handle));
                let target = |active| {
                    registry
                        .activation_target(active)
                        .map(|window| window.handle)
                };
                anyhow::ensure!(target(None) == Some(owner.handle));
                anyhow::ensure!(target(Some(owner.clone())) == Some(owner.handle));
                anyhow::ensure!(target(Some(popup_window)) == Some(popup));
                // SAFETY: Hide only the test's owner, then restore it for dialog creation.
                unsafe {
                    let _ = ShowWindow(hwnd, SW_HIDE);
                    anyhow::ensure!(target(None) == Some(popup));
                    let _ = ShowWindow(hwnd, SW_SHOWNA);
                    let _ = SetActiveWindow(hwnd);
                }
                let dialog = open_on_private_desktop(cx, WindowKind::Dialog).await?;
                let dialog = registry.get(dialog).unwrap().handle;
                // SAFETY: The live owner was disabled during dialog creation.
                anyhow::ensure!(!unsafe { IsWindowEnabled(hwnd) }.as_bool());
                anyhow::ensure!(platform.window_stack() == Some(vec![popup, dialog, owner.handle]));
                anyhow::ensure!(target(Some(owner.clone())) == Some(dialog));
                Ok(())
            },
        )?
    }

    #[test]
    fn window_activation_skips_destroyed_target() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                cx.update(|window, _| window.activate_window())?;
                // SAFETY: Destroy our hidden HWND before the executor handles activation.
                unsafe {
                    super::DestroyWindow(hwnd)?;
                }
                cx.foreground_executor().spawn(async {}).await;
                anyhow::ensure!(inner.state.pending_show.get().is_some());
                Ok(())
            },
        )?
    }

    #[test]
    fn activation_notification_skips_destroyed_target() -> anyhow::Result<()> {
        use super::{LPARAM, SendMessageW, WA_ACTIVE, WM_ACTIVATE, WPARAM};
        use gpui::WindowBounds;
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let notified = Rc::new(Cell::new(false));
                inner.state.callbacks.active_status_change.set(Box::new({
                    let notified = notified.clone();
                    move |_| notified.set(true)
                }));
                // SAFETY: Both the scalar activation message and destruction target this
                // thread's live window before its queued focus notification can run.
                unsafe {
                    SendMessageW(
                        hwnd,
                        WM_ACTIVATE,
                        Some(WPARAM(WA_ACTIVE as usize)),
                        Some(LPARAM(0)),
                    );
                    super::DestroyWindow(hwnd)?;
                }
                cx.foreground_executor().spawn(async {}).await;
                anyhow::ensure!(!notified.get());
                Ok(())
            },
        )?
    }

    #[test]
    fn mouse_leave_skips_a_closed_window_awaiting_destruction() -> anyhow::Result<()> {
        use super::{LPARAM, SendMessageW, WPARAM};
        use gpui::{PlatformInput, WindowBounds};
        use std::rc::Rc;
        use windows::Win32::UI::{
            Controls::WM_MOUSELEAVE,
            WindowsAndMessaging::{IsWindow, WM_LBUTTONDOWN},
        };

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let closed = Rc::new(Cell::new(false));
                let hover_changes = Rc::new(Cell::new(0));
                let mouse_exits = Rc::new(Cell::new(0));
                let callbacks = &inner.state.callbacks;
                callbacks.hover_status_change.set(Box::new({
                    let hover_changes = hover_changes.clone();
                    move |_| hover_changes.update(|count| count + 1)
                }));
                // Close from the input callback, as a click handler does.
                callbacks.input.set(Box::new({
                    let mut cx = cx.clone();
                    let closed = closed.clone();
                    let mouse_exits = mouse_exits.clone();
                    move |input| {
                        match input {
                            PlatformInput::MouseDown(_) => {
                                let removed = cx.update(|window, _| window.remove_window());
                                closed.set(removed.is_ok());
                            }
                            PlatformInput::MouseExited(_) => mouse_exits.update(|count| count + 1),
                            _ => {}
                        }
                        Default::default()
                    }
                }));
                // SAFETY: The messages carry no pointers and target this thread's window.
                // Its queued destruction can't run before this task yields.
                unsafe {
                    SendMessageW(hwnd, WM_MOUSELEAVE, None, None);
                    anyhow::ensure!((hover_changes.take(), mouse_exits.take()) == (1, 1));

                    SendMessageW(hwnd, WM_LBUTTONDOWN, Some(WPARAM(1)), Some(LPARAM(0)));
                    anyhow::ensure!(closed.get());
                    anyhow::ensure!(IsWindow(Some(hwnd)).as_bool());
                    SendMessageW(hwnd, WM_MOUSELEAVE, None, None);
                }
                anyhow::ensure!((hover_changes.get(), mouse_exits.get()) == (0, 0));
                Ok(())
            },
        )?
    }

    #[test]
    fn registry_skips_a_window_destroyed_during_dispatch() -> anyhow::Result<()> {
        use gpui::{AppContext, Empty, WindowBounds, WindowOptions};
        use std::rc::Rc;
        use windows::Win32::UI::WindowsAndMessaging::DestroyWindow;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, first, _| {
                let first_window = platform.window_for_test(first).unwrap();
                let registry = &first_window.resources.registry;
                let vsync = registry.vsync_windows().upgrade().unwrap();
                let mut open = async || {
                    let options = WindowOptions {
                        show: false,
                        ..Default::default()
                    };
                    let handle = cx.open_window(options, |_, cx| cx.new(|_| Empty)).await?;
                    handle.update(cx, |_, window, _| window_hwnd(window))
                };
                let middle = open().await?;
                let last = open().await?;
                let middle_window = registry.get(middle).unwrap();
                let last_window = registry.get(last).unwrap();
                anyhow::ensure!(vsync.contains(middle));
                let mut visited = Vec::new();
                registry.for_each_live_window(|hwnd| {
                    visited.push(hwnd);
                    if hwnd == first {
                        // SAFETY: The middle HWND is live on this thread. DestroyWindow
                        // synchronously re-enters the registry through WM_DESTROY.
                        unsafe {
                            DestroyWindow(middle).unwrap();
                        }
                    }
                });
                anyhow::ensure!(visited == [first, last], "visited {visited:?}");
                anyhow::ensure!(middle_window.destroyed.get());
                anyhow::ensure!(registry.get(middle).is_none() && !vsync.contains(middle));
                for (hwnd, window) in [(first, &first_window), (last, &last_window)] {
                    anyhow::ensure!(Rc::ptr_eq(window, &registry.get(hwnd).unwrap()));
                    anyhow::ensure!(vsync.contains(hwnd));
                }
                Ok(())
            },
        )?
    }

    #[test]
    fn hit_test_skips_a_closed_window_awaiting_destruction() -> anyhow::Result<()> {
        use super::{LPARAM, SendMessageW};
        use gpui::{WindowBounds, WindowControlArea};
        use std::rc::Rc;
        use windows::Win32::UI::WindowsAndMessaging::{IsWindow, WM_NCHITTEST};

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let hit_tests = Rc::new(Cell::new(0));
                inner.state.callbacks.hit_test_window_control.set(Box::new({
                    let hit_tests = hit_tests.clone();
                    move |_| {
                        hit_tests.update(|count| count + 1);
                        Some(WindowControlArea::Close)
                    }
                }));
                // SAFETY: The message carries coordinates and targets this thread's live window.
                unsafe {
                    SendMessageW(hwnd, WM_NCHITTEST, None, Some(LPARAM(0)));
                    anyhow::ensure!(hit_tests.take() == 1);

                    // Removing the window unregisters it before its queued destruction runs.
                    cx.update(|window, _| window.remove_window())?;
                    anyhow::ensure!(IsWindow(Some(hwnd)).as_bool());
                    SendMessageW(hwnd, WM_NCHITTEST, None, Some(LPARAM(0)));
                }
                anyhow::ensure!(hit_tests.get() == 0);
                Ok(())
            },
        )?
    }

    #[test]
    fn destruction_during_creation_does_not_register_a_dead_window() -> anyhow::Result<()> {
        use crate::graphics::WindowGraphics;
        use gpui::{AppContext, Empty, WindowBounds, WindowKind, WindowOptions, WindowParams};
        use std::rc::Rc;
        use windows::Win32::UI::WindowsAndMessaging::DestroyWindow;

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, first, bounds| {
                let first_window = platform.window_for_test(first).unwrap();
                let resources = &first_window.resources;
                let vsync = resources.registry.vsync_windows().upgrade().unwrap();
                let params = WindowParams {
                    window_bounds: WindowBounds::Windowed(bounds),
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
                let window = resources.create_window(
                    first_window.handle,
                    &params,
                    WindowGraphics::Unrendered,
                )?;
                let hwnd = window.hwnd;
                // SAFETY: The newly placed window is live and belongs to this UI thread.
                unsafe {
                    DestroyWindow(hwnd)?;
                }
                anyhow::ensure!(resources.registry.register(&window).is_err());
                anyhow::ensure!(
                    !vsync.contains(hwnd),
                    "destroyed window registered for vsync"
                );
                anyhow::ensure!(resources.registry.get(hwnd).is_none());
                drop(window);

                let options = WindowOptions {
                    show: false,
                    ..Default::default()
                };
                let second = cx.open_window(options, |_, cx| cx.new(|_| Empty)).await?;
                let hwnd = second.update(cx, |_, window, _| window_hwnd(window))?;
                anyhow::ensure!(resources.registry.get(hwnd).is_some() && vsync.contains(hwnd));
                second.update(cx, |_, window, _| window.remove_window())?;
                anyhow::ensure!(resources.registry.get(hwnd).is_none() && !vsync.contains(hwnd));
                anyhow::ensure!(Rc::ptr_eq(
                    &first_window,
                    &resources.registry.get(first).unwrap()
                ));
                anyhow::ensure!(vsync.contains(first));
                Ok(())
            },
        )?
    }

    #[test]
    fn caption_capture_loss_balances_mouse_down() -> anyhow::Result<()> {
        use gpui::{DispatchEventResult, PlatformInput};
        use std::rc::Rc;
        use windows::Win32::{
            Foundation::WPARAM,
            UI::{
                Input::KeyboardAndMouse::{GetCapture, ReleaseCapture, SetCapture},
                WindowsAndMessaging::{
                    SendMessageW, WM_CANCELMODE, WM_LBUTTONDOWN, WM_NCLBUTTONDOWN,
                },
            },
        };

        let mut counts = Vec::new();
        for (propagate, next_press) in [(true, false), (false, false), (true, true)] {
            let (captured, released, releases) =
                with_custom_title_bar(move |_, hwnd, _, platform| {
                    let inner = platform.window_for_test(hwnd).unwrap();
                    let releases = Rc::new(Cell::new(0));
                    inner.state.callbacks.input.set(Box::new({
                        let releases = releases.clone();
                        move |event| {
                            if let PlatformInput::MouseUp(event) = event
                                && event.button == MouseButton::Left
                            {
                                releases.set(releases.get() + 1);
                            }
                            DispatchEventResult {
                                propagate,
                                default_prevented: false,
                            }
                        }
                    }));
                    // SAFETY: Both HWNDs are live on this UI thread. The messages carry no pointers.
                    unsafe {
                        SendMessageW(hwnd, WM_NCLBUTTONDOWN, Some(WPARAM(HTCLOSE as usize)), None);
                        let captured = GetCapture() == hwnd;
                        if propagate {
                            SendMessageW(hwnd, WM_CANCELMODE, None, None);
                        } else {
                            SetCapture(inner.resources.platform_window_handle);
                            ReleaseCapture().unwrap();
                        }
                        let released = GetCapture().is_invalid();
                        if next_press {
                            SendMessageW(hwnd, WM_LBUTTONDOWN, None, None);
                            assert!(inner.state.pending_capture_cancel.borrow().is_none());
                            ReleaseCapture().unwrap();
                        }
                        (captured, released, releases)
                    }
                })?;
            assert!(captured && released);
            counts.push(releases.get());
        }
        assert_eq!(counts, [1, 1, 1]);
        Ok(())
    }

    #[test]
    fn a_popup_without_a_title_bar_has_no_resize_edge() -> anyhow::Result<()> {
        use gpui::{AppContext, Empty, WindowKind, WindowOptions};
        use windows::Win32::{
            Foundation::{LPARAM, RECT},
            UI::WindowsAndMessaging::{
                GetWindowRect, HTTOP, HTTOPLEFT, HTTOPRIGHT, SendMessageW, WM_NCHITTEST,
            },
        };

        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let hits = inspect_window_on(
            platform,
            gpui::WindowBounds::Windowed,
            None,
            async |cx, _, _| -> anyhow::Result<_> {
                let mut hits = Vec::new();
                for kind in [WindowKind::Normal, WindowKind::PopUp] {
                    let options = WindowOptions {
                        show: false,
                        titlebar: None,
                        kind,
                        ..Default::default()
                    };
                    let handle = cx.open_window(options, |_, cx| cx.new(|_| Empty)).await?;
                    let hwnd = handle.update(cx, |_, window, _| window_hwnd(window))?;
                    let mut rect = RECT::default();
                    // SAFETY: The test owns this live HWND, and `rect` is writable.
                    unsafe { GetWindowRect(hwnd, &mut rect)? };
                    let y = rect.top + 2;
                    hits.push(
                        [rect.left, (rect.left + rect.right) / 2, rect.right - 1].map(|x| {
                            let point = LPARAM((x as u16 as u32 | (y as u32) << 16) as isize);
                            // SAFETY: The test owns this live HWND.
                            unsafe { SendMessageW(hwnd, WM_NCHITTEST, None, Some(point)).0 as u32 }
                        }),
                    );
                }
                Ok(hits)
            },
        )??;
        assert_eq!(hits[0], [HTTOPLEFT, HTTOP, HTTOPRIGHT]);
        assert!(
            !hits[1]
                .iter()
                .any(|hit| [HTTOPLEFT, HTTOP, HTTOPRIGHT].contains(hit)),
            "a popup got {:?}",
            hits[1]
        );
        Ok(())
    }

    #[test]
    fn input_region_empty_makes_window_click_through_and_resets() -> anyhow::Result<()> {
        use gpui::{AppContext, Bounds, Empty, WindowBounds, WindowOptions, point, px, size};
        use windows::Win32::{
            Foundation::{LPARAM, POINT},
            Graphics::Gdi::ClientToScreen,
            UI::WindowsAndMessaging::{
                GWL_EXSTYLE, HTCLIENT, HTTRANSPARENT, SW_SHOWNA, SendMessageW, ShowWindow,
                WINDOW_EX_STYLE, WM_NCHITTEST, WS_EX_TRANSPARENT, WindowFromPoint,
            },
        };

        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform,
            WindowBounds::Windowed,
            None,
            async |cx, _, _| -> anyhow::Result<()> {
                let bounds = WindowBounds::Windowed(Bounds::new(
                    point(px(120.), px(120.)),
                    size(px(240.), px(180.)),
                ));
                let options = || WindowOptions {
                    window_bounds: Some(bounds),
                    show: false,
                    ..Default::default()
                };
                let bottom = cx.open_window(options(), |_, cx| cx.new(|_| Empty)).await?;
                let top = cx.open_window(options(), |_, cx| cx.new(|_| Empty)).await?;
                let bottom_hwnd = bottom.update(cx, |_, window, _| window_hwnd(window))?;
                let top_hwnd = top.update(cx, |_, window, _| window_hwnd(window))?;

                let ex_style =
                    |hwnd| WINDOW_EX_STYLE(super::get_window_long(hwnd, GWL_EXSTYLE) as u32);
                let pack = |p: POINT| LPARAM((p.x as u16 as u32 | (p.y as u32) << 16) as isize);

                // SAFETY: Both HWNDs belong to this test thread on the private desktop.
                let center = unsafe {
                    let _ = ShowWindow(bottom_hwnd, SW_SHOWNA);
                    let _ = ShowWindow(top_hwnd, SW_SHOWNA);
                    let mut center = POINT { x: 60, y: 60 };
                    anyhow::ensure!(ClientToScreen(top_hwnd, &mut center).as_bool());
                    center
                };
                let initial_style = ex_style(top_hwnd);
                anyhow::ensure!(!initial_style.contains(WS_EX_TRANSPARENT));
                // SAFETY: `top_hwnd` is live on this thread.
                unsafe {
                    anyhow::ensure!(
                        SendMessageW(top_hwnd, WM_NCHITTEST, None, Some(pack(center))).0
                            == HTCLIENT as isize
                    );
                    anyhow::ensure!(WindowFromPoint(center) == top_hwnd);
                }

                top.update(cx, |_, window, _| window.set_input_region(Some(&[])))?;
                anyhow::ensure!(ex_style(top_hwnd).contains(WS_EX_TRANSPARENT));
                // SAFETY: Both HWNDs are live on this thread.
                unsafe {
                    anyhow::ensure!(
                        SendMessageW(top_hwnd, WM_NCHITTEST, None, Some(pack(center))).0
                            == HTTRANSPARENT as isize
                    );
                    anyhow::ensure!(WindowFromPoint(center) == bottom_hwnd);
                }

                top.update(cx, |_, window, _| window.set_input_region(None))?;
                anyhow::ensure!(ex_style(top_hwnd) == initial_style);
                // SAFETY: `top_hwnd` is live on this thread.
                unsafe {
                    anyhow::ensure!(
                        SendMessageW(top_hwnd, WM_NCHITTEST, None, Some(pack(center))).0
                            == HTCLIENT as isize
                    );
                    anyhow::ensure!(WindowFromPoint(center) == top_hwnd);
                }
                Ok(())
            },
        )?
    }

    #[test]
    fn input_region_rects_filter_hit_testing() -> anyhow::Result<()> {
        use gpui::{AppContext, Bounds, Empty, WindowBounds, WindowOptions, point, px, size};
        use windows::Win32::{
            Foundation::{LPARAM, POINT},
            Graphics::Gdi::ClientToScreen,
            UI::WindowsAndMessaging::{
                GWL_EXSTYLE, HTCLIENT, HTTRANSPARENT, SendMessageW, WINDOW_EX_STYLE, WM_NCHITTEST,
                WS_EX_TRANSPARENT,
            },
        };

        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform,
            WindowBounds::Windowed,
            None,
            async |cx, _, _| -> anyhow::Result<()> {
                let handle = cx
                    .open_window(
                        WindowOptions {
                            window_bounds: Some(WindowBounds::Windowed(Bounds::new(
                                point(px(100.), px(100.)),
                                size(px(240.), px(180.)),
                            ))),
                            show: false,
                            ..Default::default()
                        },
                        |_, cx| cx.new(|_| Empty),
                    )
                    .await?;
                let (hwnd, scale) = handle.update(cx, |_, window, _| {
                    (window_hwnd(window), window.scale_factor())
                })?;
                let hit = |logical_x: f32, logical_y: f32| -> anyhow::Result<isize> {
                    let mut p = POINT {
                        x: (logical_x * scale).round() as i32,
                        y: (logical_y * scale).round() as i32,
                    };
                    // SAFETY: `hwnd` is live on this thread and `p` is valid stack storage.
                    unsafe {
                        anyhow::ensure!(ClientToScreen(hwnd, &mut p).as_bool());
                        let lparam = LPARAM((p.x as u16 as u32 | (p.y as u32) << 16) as isize);
                        Ok(SendMessageW(hwnd, WM_NCHITTEST, None, Some(lparam)).0)
                    }
                };
                let ex_style = || WINDOW_EX_STYLE(super::get_window_long(hwnd, GWL_EXSTYLE) as u32);

                let rect = Bounds::new(point(px(20.), px(15.)), size(px(60.), px(40.)));
                handle.update(cx, |_, window, _| window.set_input_region(Some(&[rect])))?;
                anyhow::ensure!(!ex_style().contains(WS_EX_TRANSPARENT));
                anyhow::ensure!(hit(20., 15.)? == HTCLIENT as isize);
                anyhow::ensure!(hit(50., 35.)? == HTCLIENT as isize);
                anyhow::ensure!(hit(10., 10.)? == HTTRANSPARENT as isize);
                anyhow::ensure!(hit(80., 35.)? == HTTRANSPARENT as isize);

                let degenerate = Bounds::new(point(px(20.), px(15.)), size(px(0.), px(40.)));
                handle.update(cx, |_, window, _| {
                    window.set_input_region(Some(&[degenerate]))
                })?;
                anyhow::ensure!(ex_style().contains(WS_EX_TRANSPARENT));
                anyhow::ensure!(hit(20., 15.)? == HTTRANSPARENT as isize);

                handle.update(cx, |_, window, _| window.set_input_region(None))?;
                anyhow::ensure!(!ex_style().contains(WS_EX_TRANSPARENT));
                anyhow::ensure!(hit(10., 10.)? == HTCLIENT as isize);
                Ok(())
            },
        )?
    }

    #[test]
    fn captured_caption_release_respects_resize_border() -> anyhow::Result<()> {
        use gpui::{DispatchEventResult, PlatformInput, WindowControlArea};
        use std::rc::Rc;
        use windows::Win32::{
            Foundation::{LPARAM, POINT, RECT, WPARAM},
            Graphics::Gdi::ScreenToClient,
            UI::{
                Input::KeyboardAndMouse::GetCapture,
                WindowsAndMessaging::{
                    GetWindowRect, HTTOP, MSG, PM_REMOVE, PeekMessageW, SendMessageW, WM_CLOSE,
                    WM_LBUTTONUP, WM_NCHITTEST, WM_NCLBUTTONDOWN,
                },
            },
        };

        let (border, results) = with_custom_title_bar(|_, hwnd, _, platform| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let pack = |p: POINT| LPARAM((p.x as u16 as u32 | (p.y as u32) << 16) as isize);
            // SAFETY: The HWND belongs to this thread, and rect and edge are writable.
            let (down, edge, border) = unsafe {
                let mut rect = RECT::default();
                GetWindowRect(hwnd, &mut rect).unwrap();
                let mut edge = POINT {
                    x: (rect.left + rect.right) / 2,
                    y: rect.top + 2,
                };
                let down = pack(POINT {
                    x: edge.x,
                    y: edge.y + 32,
                });
                inner
                    .state
                    .callbacks
                    .hit_test_window_control
                    .set(Box::new(|_| Some(WindowControlArea::Close)));
                let border = SendMessageW(hwnd, WM_NCHITTEST, None, Some(pack(edge))).0;
                ScreenToClient(hwnd, &mut edge).ok().unwrap();
                (down, edge, border)
            };
            let inside = POINT { x: 32, y: 32 };
            let results = [
                (POINT { x: -20, y: -20 }, None, true),
                (edge, Some(WindowControlArea::Close), true),
                (inside, Some(WindowControlArea::Max), true),
                (inside, Some(WindowControlArea::Close), false),
                (inside, Some(WindowControlArea::Close), true),
            ]
            .map(|(position, area, propagate)| {
                let hit = Rc::new(Cell::new(Some(WindowControlArea::Close)));
                inner.state.callbacks.hit_test_window_control.set(Box::new({
                    let hit = hit.clone();
                    move |_| hit.get()
                }));
                inner.state.callbacks.input.set(Box::new(move |event| {
                    if matches!(event, PlatformInput::MouseUp(_)) {
                        hit.set(area);
                    }
                    DispatchEventResult {
                        propagate: propagate || !matches!(event, PlatformInput::MouseDown(_)),
                        default_prevented: false,
                    }
                }));
                // SAFETY: Send coordinates to this live HWND and remove only its close requests.
                unsafe {
                    SendMessageW(
                        hwnd,
                        WM_NCLBUTTONDOWN,
                        Some(WPARAM(HTCLOSE as usize)),
                        Some(down),
                    );
                    let captured = GetCapture() == hwnd;
                    SendMessageW(hwnd, WM_LBUTTONUP, None, Some(pack(position)));
                    let close = || {
                        PeekMessageW(
                            &mut MSG::default(),
                            Some(hwnd),
                            WM_CLOSE,
                            WM_CLOSE,
                            PM_REMOVE,
                        )
                        .as_bool()
                    };
                    (captured, GetCapture().is_invalid(), close(), close())
                }
            });
            (border, results)
        })?;
        assert_eq!(border, HTTOP as isize);
        for (captured, released, _, duplicate) in results {
            assert!(captured && released && !duplicate);
        }
        assert_eq!(
            results.map(|(_, _, close, _)| close),
            [false, false, false, false, true]
        );
        Ok(())
    }

    #[test]
    fn caption_buttons_from_native_hit_tests() {
        assert_eq!(CaptionButton::from_hit(HTCAPTION), None);
        assert_eq!(CaptionButton::from_hit(HTCLOSE), Some(CaptionButton::Close));
        assert_eq!(
            CaptionButton::from_hit(HTMINBUTTON),
            Some(CaptionButton::Minimize)
        );
        assert_eq!(
            CaptionButton::from_hit(HTMAXBUTTON),
            Some(CaptionButton::Maximize)
        );
    }

    fn mouse_release_counts(
        send: impl FnOnce(super::HWND) + 'static,
    ) -> anyhow::Result<Vec<(MouseButton, usize)>> {
        use gpui::{DispatchEventResult, PlatformInput};
        use std::{cell::RefCell, rc::Rc};

        with_custom_title_bar(move |_, hwnd, _, platform| {
            let inner = platform.window_for_test(hwnd).unwrap();
            inner
                .state
                .click_state
                .double_click_interval
                .set(Duration::MAX);
            let counts = Rc::new(RefCell::new(Vec::new()));
            inner.state.callbacks.input.set(Box::new({
                let counts = counts.clone();
                move |event| {
                    if let PlatformInput::MouseUp(event) = event {
                        counts.borrow_mut().push((event.button, event.click_count));
                    }
                    // The app takes the press, so Windows starts no move loop to eat the release.
                    DispatchEventResult {
                        propagate: false,
                        default_prevented: true,
                    }
                }
            }));
            send(hwnd);
            counts.take()
        })
    }

    #[test]
    fn overlapping_mouse_buttons_keep_their_own_click_counts() -> anyhow::Result<()> {
        use windows::Win32::{
            Foundation::WPARAM,
            System::SystemServices::{MK_LBUTTON, MK_RBUTTON},
            UI::WindowsAndMessaging::{
                SendMessageW, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_RBUTTONDOWN, WM_RBUTTONUP,
            },
        };

        let counts = mouse_release_counts(|hwnd| {
            for (message, held) in [
                (WM_LBUTTONDOWN, MK_LBUTTON.0),
                (WM_LBUTTONUP, 0),
                (WM_LBUTTONDOWN, MK_LBUTTON.0),
                (WM_RBUTTONDOWN, MK_LBUTTON.0 | MK_RBUTTON.0),
                (WM_LBUTTONUP, MK_RBUTTON.0),
                (WM_RBUTTONUP, 0),
                (WM_LBUTTONDOWN, MK_LBUTTON.0),
                (WM_LBUTTONUP, 0),
            ] {
                // SAFETY: The test owns this window and the messages carry only button flags and coordinates.
                unsafe { SendMessageW(hwnd, message, Some(WPARAM(held as usize)), None) };
            }
        })?;
        assert_eq!(
            counts,
            [
                (MouseButton::Left, 1),
                (MouseButton::Left, 2),
                (MouseButton::Right, 1),
                (MouseButton::Left, 1),
            ]
        );
        Ok(())
    }

    #[test]
    fn a_press_that_waited_counts_from_when_it_was_made() -> anyhow::Result<()> {
        use gpui::DispatchEventResult;
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            System::{SystemInformation::GetTickCount, SystemServices::MK_LBUTTON},
            UI::WindowsAndMessaging::{
                DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, PostMessageW, WM_LBUTTONDOWN,
            },
        };

        let (counted, made) = with_custom_title_bar(|_, hwnd, _, platform| {
            let inner = platform.window_for_test(hwnd).unwrap();
            inner
                .state
                .callbacks
                .input
                .set(Box::new(|_| DispatchEventResult {
                    propagate: false,
                    default_prevented: true,
                }));
            let mut message = MSG::default();
            // SAFETY: The test owns this window and its thread, the message carries only button
            // flags and coordinates, and `message` is writable.
            unsafe {
                let flags = WPARAM(MK_LBUTTON.0 as usize);
                PostMessageW(Some(hwnd), WM_LBUTTONDOWN, flags, LPARAM(0)).unwrap();
                // The press waits in the queue for one step of the clock, as during a slow frame.
                let posted = GetTickCount();
                while GetTickCount() == posted {
                    std::hint::spin_loop();
                }
                let (first, last) = (WM_LBUTTONDOWN, WM_LBUTTONDOWN);
                let found = PeekMessageW(&mut message, Some(hwnd), first, last, PM_REMOVE);
                assert!(found.as_bool());
                DispatchMessageW(&message);
            }
            let last = inner.state.click_state.clicks.borrow().last;
            (last.map(|(_, press)| press.0), Some(message.time))
        })?;
        assert_eq!(counted, made);
        Ok(())
    }

    #[test]
    fn title_bar_releases_keep_the_click_count() -> anyhow::Result<()> {
        use windows::Win32::{
            Foundation::WPARAM,
            UI::WindowsAndMessaging::{
                HTCAPTION, SendMessageW, WM_NCLBUTTONDBLCLK, WM_NCLBUTTONDOWN, WM_NCLBUTTONUP,
                WM_NCRBUTTONDOWN, WM_NCRBUTTONUP,
            },
        };

        let counts = mouse_release_counts(|hwnd| {
            for message in [
                WM_NCLBUTTONDOWN,
                WM_NCLBUTTONUP,
                WM_NCLBUTTONDBLCLK,
                WM_NCLBUTTONUP,
                WM_NCRBUTTONDOWN,
                WM_NCRBUTTONUP,
                WM_NCRBUTTONDOWN,
                WM_NCRBUTTONUP,
            ] {
                // SAFETY: These mouse messages carry coordinates, not pointers.
                unsafe { SendMessageW(hwnd, message, Some(WPARAM(HTCAPTION as usize)), None) };
            }
        })?;
        assert_eq!(
            counts,
            [
                (gpui::MouseButton::Left, 1),
                (gpui::MouseButton::Left, 2),
                (gpui::MouseButton::Right, 1),
                (gpui::MouseButton::Right, 2),
            ]
        );
        Ok(())
    }

    #[test]
    fn cursor_selection_reads_the_latest_style_before_dispatch() -> anyhow::Result<()> {
        use crate::util::load_cursor;
        use gpui::{CursorStyle, Platform};
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            UI::WindowsAndMessaging::{HTCLIENT, SendMessageW, SetCursor, WM_SETCURSOR},
        };

        let (displayed, hand) = with_custom_title_bar(|_, hwnd, _, platform| {
            let hand = load_cursor(CursorStyle::PointingHand).unwrap();
            platform.set_cursor_style(CursorStyle::IBeam);
            platform.set_cursor_style(CursorStyle::PointingHand);
            // SAFETY: The test HWND and shared system cursors outlive dispatch.
            let displayed = unsafe {
                let previous = SetCursor(None);
                SendMessageW(
                    hwnd,
                    WM_SETCURSOR,
                    Some(WPARAM(hwnd.0 as usize)),
                    Some(LPARAM(HTCLIENT as isize)),
                );
                SetCursor((!previous.is_invalid()).then_some(previous))
            };
            (displayed, hand)
        })?;
        assert_eq!(displayed, hand);
        Ok(())
    }

    #[test]
    fn restoring_the_cursor_leaves_resize_borders_to_windows() -> anyhow::Result<()> {
        use crate::util::load_cursor;
        use gpui::{CursorStyle, Platform};
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            UI::WindowsAndMessaging::{
                HTLEFT, SendMessageW, SetCursor, WM_NCMOUSEMOVE, WM_SETCURSOR,
            },
        };

        let displayed = with_custom_title_bar(|_, hwnd, _, platform| {
            platform.hide_cursor_until_mouse_moves();
            // SAFETY: Both messages target the live test HWND and carry only scalar values.
            unsafe {
                let previous = SetCursor(None);
                SendMessageW(
                    hwnd,
                    WM_SETCURSOR,
                    Some(WPARAM(hwnd.0 as usize)),
                    Some(LPARAM((HTLEFT | WM_NCMOUSEMOVE << 16) as isize)),
                );
                SendMessageW(hwnd, WM_NCMOUSEMOVE, Some(WPARAM(HTLEFT as usize)), None);
                SetCursor((!previous.is_invalid()).then_some(previous))
            }
        })?;
        assert_eq!(displayed, load_cursor(CursorStyle::ResizeLeftRight)?);
        Ok(())
    }

    #[test]
    fn returning_from_the_title_bar_dispatches_a_client_move() -> anyhow::Result<()> {
        use gpui::{DispatchEventResult, PlatformInput};
        use std::rc::Rc;
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            UI::WindowsAndMessaging::{SendMessageW, WM_MOUSEMOVE, WM_NCMOUSEMOVE},
        };

        let moves = with_custom_title_bar(|_, hwnd, _, platform| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let moves = Rc::new(Cell::new(0));
            let count = moves.clone();
            inner.state.callbacks.input.set(Box::new(move |event| {
                if matches!(event, PlatformInput::MouseMove(_)) {
                    count.set(count.get() + 1);
                }
                DispatchEventResult {
                    propagate: false,
                    default_prevented: false,
                }
            }));
            let client = LPARAM(0x0040_0010);
            // SAFETY: The messages target the live test window and carry only coordinates and a hit code.
            unsafe {
                SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(client));
                SendMessageW(
                    hwnd,
                    WM_NCMOUSEMOVE,
                    Some(WPARAM(HTCAPTION as usize)),
                    Some(LPARAM(0x0010_0010)),
                );
                SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(client));
            }
            moves.get()
        })?;
        assert_eq!(moves, 3);
        Ok(())
    }

    #[test]
    fn synthetic_mouse_move_keeps_the_cursor_hidden() -> anyhow::Result<()> {
        use gpui::Platform;
        use windows::Win32::UI::WindowsAndMessaging::{SendMessageW, WM_MOUSEMOVE};

        let (stationary, moved) = with_custom_title_bar(|_, hwnd, _, platform| {
            // SAFETY: The messages target the live test window and carry client coordinates.
            unsafe {
                SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(super::LPARAM(0x0010_0010)));
                platform.hide_cursor_until_mouse_moves();
                SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(super::LPARAM(0x0010_0010)));
                let stationary = platform.is_cursor_visible();
                SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(super::LPARAM(0x0010_0011)));
                (stationary, platform.is_cursor_visible())
            }
        })?;
        assert!(!stationary);
        assert!(moved);
        Ok(())
    }

    fn dispatch_cursor_refresh(platform_window: super::HWND) -> bool {
        use crate::messages::WM_GPUI_REFRESH_CURSOR;
        use windows::Win32::UI::WindowsAndMessaging::{
            DispatchMessageW, MSG, PM_REMOVE, PeekMessageW,
        };

        let mut msg = MSG::default();
        // SAFETY: Dispatch only the platform's cursor notification on its UI thread.
        unsafe {
            if !PeekMessageW(
                &mut msg,
                Some(platform_window),
                WM_GPUI_REFRESH_CURSOR,
                WM_GPUI_REFRESH_CURSOR,
                PM_REMOVE,
            )
            .as_bool()
            {
                return false;
            }
            DispatchMessageW(&msg);
        }
        true
    }

    #[test]
    fn typing_defers_cursor_refresh_until_after_input_dispatch() -> anyhow::Result<()> {
        use crate::util::load_cursor;
        use gpui::{CursorStyle, Keystroke, Platform};
        use windows::Win32::UI::{
            Input::KeyboardAndMouse::{ReleaseCapture, SetCapture},
            WindowsAndMessaging::{SendMessageW, SetCursor, WM_MOUSEMOVE},
        };

        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let arrow = load_cursor(CursorStyle::Arrow)?;
        let (visible, immediate, hidden, restored) = inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let target = inner.resources.platform_window_handle;
                let mut type_key = || {
                    cx.update(|window, cx| {
                        window.dispatch_keystroke(Keystroke::parse("a").unwrap(), cx);
                    })
                    .unwrap();
                };
                // SAFETY: Capture routes cursor updates to the live hidden window on this thread.
                unsafe {
                    SetCapture(hwnd);
                    let previous = SetCursor(Some(arrow));
                    type_key();
                    let visible = platform.is_cursor_visible();
                    let immediate = SetCursor(Some(arrow));
                    let hidden = dispatch_cursor_refresh(target).then(|| SetCursor(Some(arrow)));
                    SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(super::LPARAM(0x0010_0010)));
                    type_key();
                    SendMessageW(hwnd, WM_MOUSEMOVE, None, Some(super::LPARAM(0x0010_0011)));
                    SetCursor(None);
                    let restored = dispatch_cursor_refresh(target).then(|| SetCursor(None));
                    SetCursor((!previous.is_invalid()).then_some(previous));
                    ReleaseCapture().unwrap();
                    (visible, immediate, hidden, restored)
                }
            },
        )?;
        assert!(!visible);
        assert_eq!(immediate, arrow);
        assert!(hidden.is_some_and(|cursor| cursor.is_invalid()));
        assert_eq!(restored, Some(arrow));
        Ok(())
    }

    #[test]
    fn cursor_refresh_respects_capture_but_not_stale_hover() -> anyhow::Result<()> {
        use crate::util::load_cursor;
        use gpui::{CursorStyle, Platform};
        use windows::Win32::UI::{
            Input::KeyboardAndMouse::{ReleaseCapture, SetCapture},
            WindowsAndMessaging::SetCursor,
        };

        let (captured, released) = with_custom_title_bar(|_, hwnd, _, platform| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let arrow = load_cursor(CursorStyle::Arrow).unwrap();
            // SAFETY: Dispatch only the platform's cursor notification on its UI thread.
            let refresh = || unsafe {
                let previous = SetCursor(Some(arrow));
                let posted = dispatch_cursor_refresh(inner.resources.platform_window_handle);
                let displayed = SetCursor((!previous.is_invalid()).then_some(previous));
                posted.then_some(displayed)
            };
            // SAFETY: Capture is scoped to the live test HWND on this thread.
            unsafe { SetCapture(hwnd) };
            platform.set_cursor_style(CursorStyle::IBeam);
            platform.set_cursor_style(CursorStyle::PointingHand);
            let captured = refresh();
            // SAFETY: Release the capture acquired above before processing the next message.
            unsafe { ReleaseCapture() }.unwrap();
            inner.state.hovered.set(true);
            let released = refresh();
            (captured, released)
        })?;
        assert_eq!(captured, Some(load_cursor(CursorStyle::PointingHand)?));
        assert_eq!(released, Some(load_cursor(CursorStyle::Arrow)?));
        Ok(())
    }

    #[test]
    fn custom_title_bar_keeps_the_client_below_the_visible_frame() -> anyhow::Result<()> {
        use windows::Win32::UI::WindowsAndMessaging::{GetWindowInfo, WINDOWINFO};
        if crate::util::windows_build_number() < 22000 {
            return Ok(());
        }
        let (info, thickness, frame, requested) =
            with_custom_title_bar(|_, hwnd, requested, _| {
                let mut info = WINDOWINFO {
                    cbSize: std::mem::size_of::<WINDOWINFO>() as u32,
                    ..Default::default()
                };
                // SAFETY: The window is alive and info has the required size.
                unsafe { GetWindowInfo(hwnd, &mut info) }.unwrap();
                (
                    info,
                    super::visible_frame_thickness(hwnd).unwrap(),
                    visible_frame(hwnd),
                    requested,
                )
            })?;
        assert_eq!(info.rcClient.top - info.rcWindow.top, thickness);
        assert_eq!(frame, requested);
        assert_eq!(info.rcClient.top, requested.top().0 + thickness);
        Ok(())
    }

    #[test]
    fn set_bounds_places_the_visible_frame_and_ignores_disconnected_display() -> anyhow::Result<()>
    {
        use gpui::{DisplayId, WindowBounds};

        let (frame, reported, requested) =
            inspect_window(WindowBounds::Windowed, None, async |cx, hwnd, initial| {
                let requested = Bounds::new(
                    initial.origin + point(px(30.), px(40.)),
                    size(px(520.), px(360.)),
                );
                update_and_wait(cx, |window| {
                    window.set_bounds(requested, None);
                    // An explicit disconnected monitor ID must not clobber the requested bounds.
                    window.set_bounds(
                        Bounds::new(point(px(0.), px(0.)), size(px(200.), px(200.))),
                        Some(DisplayId::new(0)),
                    );
                })
                .await;
                cx.update(|window, _| {
                    let scale = window.scale_factor();
                    (
                        visible_frame(hwnd),
                        window.bounds().to_device_pixels(scale),
                        requested.to_device_pixels(scale),
                    )
                })
                .unwrap()
            })?;
        assert_eq!(frame, requested);
        assert_eq!(reported, requested);
        Ok(())
    }

    #[test]
    fn windowed_bounds_round_trip_through_the_visible_frame() -> anyhow::Result<()> {
        check_reopen(gpui::WindowBounds::Windowed)
    }

    #[test]
    fn maximized_bounds_round_trip_through_the_visible_frame() -> anyhow::Result<()> {
        check_reopen(gpui::WindowBounds::Maximized)
    }

    #[test]
    fn bounds_observers_see_consistent_placement_during_maximize_and_restore() -> anyhow::Result<()>
    {
        use gpui::WindowBounds;

        let (frame, maximized, restored) =
            inspect_window(WindowBounds::Windowed, None, async |cx, hwnd, _| {
                let frame = save(cx).0.get_bounds();
                let observations =
                    observe_bounds(cx, |window| (window.is_maximized(), window.window_bounds()));
                maximize(hwnd);
                let maximized = observations.update(cx, |events, _| std::mem::take(events));
                restore(hwnd);
                let restored = observations.update(cx, |events, _| std::mem::take(events));
                (frame, maximized, restored)
            })?;
        assert!(!maximized.is_empty());
        assert!(!restored.is_empty());
        for state in maximized {
            assert_eq!(state, (true, WindowBounds::Maximized(frame)));
        }
        for state in restored {
            assert_eq!(state, (false, WindowBounds::Windowed(frame)));
        }
        Ok(())
    }

    #[cfg(all(feature = "d3d11", feature = "test-support"))]
    #[test]
    fn maximizing_a_minimized_window_resizes_the_render_target() -> anyhow::Result<()> {
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::new(false)?);
        inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let window = platform.window_for_test(hwnd).unwrap();
                window.show_initially();
                let initial = cx.update(|window, _| window.render_to_image())??.size();
                anyhow::ensure!(initial == window.state.client_size.get());
                update_and_wait(cx, |window| window.minimize_window()).await;
                anyhow::ensure!(minimized_after_pending_shows(hwnd));
                maximize(hwnd);
                let client = window.state.client_size.get();
                anyhow::ensure!(window.state.is_maximized() && client != initial);
                let rendered = cx.update(|window, _| window.render_to_image())??.size();
                Ok((rendered, client))
            },
        )?
        .map(|(rendered, client)| assert_eq!(rendered, client))
    }

    #[test]
    fn saved_bounds_follow_a_restore_position_windows_changes_after_maximizing()
    -> anyhow::Result<()> {
        use gpui::WindowBounds;

        // Dragging a window to the top of the screen maximizes it while its restore
        // position is still where the drag left it, above the screen. Windows
        // corrects that position later, without sending WM_MOVE or WM_SIZE.
        let (saved, fullscreen, restored, notifications) =
            inspect_window(WindowBounds::Windowed, None, async |cx, hwnd, _| {
                update_and_wait(cx, |window| {
                    let mut dragged = window.bounds();
                    dragged.origin.y = px(-16.);
                    window.set_bounds(dragged, None);
                })
                .await;
                maximize(hwnd);
                let events = observe_bounds(cx, |_| ());
                let mut placement = super::WINDOWPLACEMENT {
                    length: std::mem::size_of::<super::WINDOWPLACEMENT>() as u32,
                    ..Default::default()
                };
                // SAFETY: The HWND is live and the placement has the required length.
                unsafe {
                    super::GetWindowPlacement(hwnd, &mut placement).unwrap();
                    placement.rcNormalPosition.top += 128;
                    placement.rcNormalPosition.bottom += 128;
                    super::SetWindowPlacement(hwnd, &placement).unwrap();
                }
                let notifications = events.update(cx, |events, _| events.len());
                let saved = save(cx).0;
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                let fullscreen = save(cx).0;
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                restore(hwnd);
                (saved, fullscreen, save(cx).0.get_bounds(), notifications)
            })?;
        assert_eq!(notifications, 0, "the correction must be silent");
        assert_eq!(saved, WindowBounds::Maximized(restored));
        assert_eq!(fullscreen, WindowBounds::Fullscreen(restored));
        Ok(())
    }

    #[test]
    fn maximize_keeps_the_windowed_frame_when_the_hwnd_dpi_differs() -> anyhow::Result<()> {
        use gpui::WindowBounds;

        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let (frame, saved) = inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let frame = save(cx).0.get_bounds();
                let inner = platform.window_for_test(hwnd).unwrap();
                let scale = inner.state.scale_factor.get();
                inner.state.scale_factor.set(scale + 1.);
                maximize(hwnd);
                let saved = save(cx).0;
                inner.state.scale_factor.set(scale);
                (frame, saved)
            },
        )?;
        assert_eq!(saved, WindowBounds::Maximized(frame));
        Ok(())
    }

    #[test]
    fn a_popup_can_be_larger_than_the_monitors() -> anyhow::Result<()> {
        use gpui::{AppContext, Empty, WindowBounds, WindowKind, WindowOptions};
        use windows::Win32::UI::WindowsAndMessaging::{
            GetSystemMetrics, SM_CXMAXTRACK, SM_CYMAXTRACK,
        };

        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform,
            WindowBounds::Windowed,
            None,
            async |cx, _, _| -> anyhow::Result<()> {
                // SAFETY: Reading system metrics has no preconditions.
                let limit = unsafe {
                    size(
                        DevicePixels(GetSystemMetrics(SM_CXMAXTRACK)),
                        DevicePixels(GetSystemMetrics(SM_CYMAXTRACK)),
                    )
                };
                let scale_factor = cx.update(|window, _| window.scale_factor())?;
                let larger = |extra| limit + size(DevicePixels(extra), DevicePixels(extra));
                let requested =
                    Bounds::new(point(DevicePixels(-50), DevicePixels(-50)), larger(100));
                let options = WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(requested.to_pixels(scale_factor))),
                    show: false,
                    titlebar: None,
                    kind: WindowKind::PopUp,
                    ..Default::default()
                };
                let popup = cx.open_window(options, |_, cx| cx.new(|_| Empty)).await?;
                let opened = popup.update(cx, |_, window, _| window.bounds().size)?;
                let opened = opened.to_device_pixels(scale_factor);
                anyhow::ensure!(opened == larger(100), "opened with {opened:?}");

                popup.update(cx, |_, window, _| {
                    window.resize(larger(200).to_pixels(scale_factor));
                })?;
                // Window operations run on the foreground queue after the GPUI update.
                cx.foreground_executor().spawn(async {}).await;
                let resized = popup.update(cx, |_, window, _| window.viewport_size())?;
                let resized = resized.to_device_pixels(scale_factor);
                anyhow::ensure!(resized == larger(200), "resized to {resized:?}");
                Ok(())
            },
        )?
    }

    #[test]
    fn resize_changes_the_client_size_without_moving_the_frame() -> anyhow::Result<()> {
        let requested = size(px(520.), px(360.));
        for titlebar in [None, Some(gpui::TitlebarOptions::default())] {
            let (before, after, viewport, scale) = inspect_window(
                gpui::WindowBounds::Windowed,
                titlebar,
                async move |cx, hwnd, _| {
                    let before = visible_frame(hwnd);
                    update_and_wait(cx, |window| window.resize(requested)).await;
                    cx.update(|window, _| {
                        (
                            before,
                            visible_frame(hwnd),
                            window.viewport_size(),
                            window.scale_factor(),
                        )
                    })
                    .unwrap()
                },
            )?;
            assert_eq!(after.origin, before.origin);
            assert_eq!(
                viewport.to_device_pixels(scale),
                requested.to_device_pixels(scale)
            );
        }
        Ok(())
    }

    #[test]
    fn queued_resize_uses_the_new_dpi_and_frame_borders() -> anyhow::Result<()> {
        use windows::Win32::UI::WindowsAndMessaging::WM_DPICHANGED;

        let requested = size(px(520.), px(360.));
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let (viewport, scale) = inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let dpi = inner.state.display.get().dpi() as usize;
                let native_scale = dpi as f32 / super::USER_DEFAULT_SCREEN_DPI as f32;
                let rect = inner.state.window_rect_for_frame(inner.state.frame.get());
                let change_dpi = |dpi: usize| {
                    inner.handle_msg(
                        hwnd,
                        WM_DPICHANGED,
                        super::WPARAM(dpi | (dpi << 16)),
                        super::LPARAM(std::ptr::from_ref(&rect) as isize),
                    )
                };
                // Queue the resize at a different scale, then return to the native
                // DPI before Windows sizes the client area on the foreground queue.
                assert_eq!(change_dpi(dpi * 2), Some(0));
                assert_eq!(inner.state.scale_factor.get(), native_scale * 2.);
                cx.update(|window, _| window.resize(requested)).unwrap();
                assert_eq!(change_dpi(dpi), Some(0));
                assert_eq!(inner.state.scale_factor.get(), native_scale);
                cx.foreground_executor().spawn(async {}).await;
                cx.update(|window, _| (window.viewport_size(), window.scale_factor()))
                    .unwrap()
            },
        )?;
        assert_eq!(
            viewport.to_device_pixels(scale),
            requested.to_device_pixels(scale)
        );
        Ok(())
    }

    #[test]
    fn resize_is_ignored_while_fullscreen_or_maximized() -> anyhow::Result<()> {
        let (fullscreen, maximized) = inspect_window(
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let requested = size(px(520.), px(360.));
                let viewport = |cx: &mut gpui::AsyncWindowContext| {
                    cx.update(|window, _| window.viewport_size()).unwrap()
                };
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                let before = viewport(cx);
                update_and_wait(cx, |window| window.resize(requested)).await;
                let fullscreen = (before, viewport(cx));
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;

                maximize(hwnd);
                let before = viewport(cx);
                update_and_wait(cx, |window| window.resize(requested)).await;
                (fullscreen, (before, viewport(cx)))
            },
        )?;
        assert_eq!(fullscreen.1, fullscreen.0, "fullscreen");
        assert_eq!(maximized.1, maximized.0, "maximized");
        Ok(())
    }

    #[test]
    fn a_minimized_window_returns_in_the_size_it_was_given() -> anyhow::Result<()> {
        use super::{IsIconic, SW_RESTORE, SW_SHOWMINNOACTIVE, ShowWindow};

        let _desktop = private_desktop()?;
        for maximized in [false, true] {
            let requested = size(px(520.), px(360.));
            let (before, minimized, after, scale) = inspect_window(
                gpui::WindowBounds::Windowed,
                None,
                async move |cx, hwnd, _| {
                    let _ = visible_frame(hwnd);
                    if maximized {
                        maximize(hwnd);
                    }
                    let state = |cx: &mut gpui::AsyncWindowContext| {
                        let viewport = cx.update(|window, _| window.viewport_size()).unwrap();
                        (super::visible_frame_rect(hwnd).unwrap(), viewport)
                    };
                    let before = state(cx);
                    // SAFETY: The test owns this live HWND on its private desktop.
                    let _ = unsafe { ShowWindow(hwnd, SW_SHOWMINNOACTIVE) };
                    update_and_wait(cx, |window| window.resize(requested)).await;
                    // SAFETY: The test owns this live HWND on its private desktop.
                    let minimized = unsafe {
                        let minimized = IsIconic(hwnd).as_bool();
                        let _ = ShowWindow(hwnd, SW_RESTORE);
                        minimized
                    };
                    cx.foreground_executor().spawn(async {}).await;
                    let scale = cx.update(|window, _| window.scale_factor()).unwrap();
                    (before, minimized, state(cx), scale)
                },
            )?;
            assert!(minimized, "resizing showed the window");
            if maximized {
                assert_eq!(after, before, "maximized");
            } else {
                assert_eq!((after.0.left, after.0.top), (before.0.left, before.0.top));
                assert_eq!(
                    after.1.to_device_pixels(scale),
                    requested.to_device_pixels(scale)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn leaving_fullscreen_while_minimized_restores_the_window() -> anyhow::Result<()> {
        use super::{IsIconic, IsZoomed, SW_RESTORE, SW_SHOWMINNOACTIVE, ShowWindow};

        let _desktop = private_desktop()?;
        for maximized in [false, true] {
            let (before, minimized, restored) = inspect_window(
                gpui::WindowBounds::Windowed,
                None,
                async move |cx, hwnd, _| {
                    let _ = visible_frame(hwnd);
                    if maximized {
                        update_and_wait(cx, |window| window.zoom_window()).await;
                        // Deliver the asynchronous show.
                        minimized_after_pending_shows(hwnd);
                    }
                    let state = |cx: &mut gpui::AsyncWindowContext| {
                        // SAFETY: The test owns this live HWND.
                        let zoomed = unsafe { IsZoomed(hwnd) }.as_bool();
                        let bounds = cx.update(|window, _| window.window_bounds()).unwrap();
                        (zoomed, bounds, super::visible_frame_rect(hwnd).unwrap())
                    };
                    let before = state(cx);
                    update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                    // SAFETY: The test owns this live HWND on its private desktop.
                    let _ = unsafe { ShowWindow(hwnd, SW_SHOWMINNOACTIVE) };
                    update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                    // SAFETY: The test owns this live HWND on its private desktop.
                    let minimized = unsafe {
                        let minimized = IsIconic(hwnd).as_bool();
                        let _ = ShowWindow(hwnd, SW_RESTORE);
                        minimized
                    };
                    cx.foreground_executor().spawn(async {}).await;
                    (before, minimized, state(cx))
                },
            )?;
            assert_eq!(before.0, maximized);
            assert!(minimized, "leaving fullscreen showed the window");
            assert_eq!(restored, before, "maximized: {maximized}");
        }
        Ok(())
    }

    #[test]
    fn a_closed_window_drops_its_pointer_callbacks() -> anyhow::Result<()> {
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let (hover_dropped, input_dropped) = inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                cx.update(|window, _| window.remove_window()).unwrap();
                let callbacks = &inner.state.callbacks;
                (
                    callbacks.hover_status_change.take().is_none(),
                    callbacks.input.take().is_none(),
                )
            },
        )?;
        assert!(hover_dropped);
        assert!(input_dropped);
        Ok(())
    }

    #[test]
    fn zoom_before_first_show_toggles_the_initial_window_state() -> anyhow::Result<()> {
        use anyhow::ensure;
        use gpui::WindowBounds::{Maximized, Windowed};

        let _desktop = private_desktop()?;
        for (initial, toggles, expected) in [
            (Windowed as fn(_) -> _, 1, true),
            (Windowed, 2, false),
            (Maximized, 1, false),
            (Maximized, 2, true),
        ] {
            inspect_window(initial, None, async move |cx, hwnd, frame| {
                for _ in 0..toggles {
                    update_and_wait(cx, |window| window.zoom_window()).await;
                }
                ensure!(!cx.update(|window, _| window.is_visible())?);
                update_and_wait(cx, |window| window.activate_window()).await;
                let (visible, maximized, scale) = cx.update(|window, _| {
                    (
                        window.is_visible(),
                        window.is_maximized(),
                        window.scale_factor(),
                    )
                })?;
                ensure!(visible);
                ensure!(maximized == expected);
                if !expected {
                    ensure!(visible_frame(hwnd) == frame.to_device_pixels(scale));
                }
                Ok(())
            })??;
        }
        Ok(())
    }

    #[test]
    fn titlebar_double_click_toggles_maximize_only_when_resizable() -> anyhow::Result<()> {
        use anyhow::ensure;
        use gpui::{AppContext, Empty, WindowBounds, WindowOptions};

        let _desktop = private_desktop()?;
        inspect_window(WindowBounds::Windowed, None, async |cx, _, initial| {
            for is_resizable in [true, false] {
                let options = WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(initial)),
                    is_resizable,
                    show: false,
                    ..Default::default()
                };
                let window = cx.open_window(options, |_, cx| cx.new(|_| Empty)).await?;
                let mut cx = window.update(cx, |_, window, cx| window.to_async(cx))?;
                update_and_wait(&mut cx, |window| window.activate_window()).await;
                ensure!(cx.update(|window, _| !window.is_maximized())?);

                update_and_wait(&mut cx, |window| window.titlebar_double_click()).await;
                let after_first = cx.update(|window, _| window.is_maximized())?;
                ensure!(
                    after_first == is_resizable,
                    "first double-click: resizable={is_resizable}, maximized={after_first}"
                );

                update_and_wait(&mut cx, |window| window.titlebar_double_click()).await;
                let after_second = cx.update(|window, _| window.is_maximized())?;
                ensure!(
                    !after_second,
                    "second double-click: resizable={is_resizable}, maximized={after_second}"
                );
            }
            Ok(())
        })?
    }

    #[test]
    fn window_controls_reflect_resizable_and_minimizable() -> anyhow::Result<()> {
        use anyhow::ensure;
        use gpui::{AppContext, Empty, WindowBounds, WindowOptions};

        let _desktop = private_desktop()?;
        inspect_window(WindowBounds::Windowed, None, async |cx, _, initial| {
            for (is_resizable, is_minimizable) in
                [(true, true), (true, false), (false, true), (false, false)]
            {
                let options = WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(initial)),
                    is_resizable,
                    is_minimizable,
                    show: false,
                    ..Default::default()
                };
                let window = cx.open_window(options, |_, cx| cx.new(|_| Empty)).await?;
                let controls = window.update(cx, |_, window, _| window.window_controls())?;
                ensure!(
                    controls.maximize == is_resizable && controls.minimize == is_minimizable,
                    "expected maximize={is_resizable} minimize={is_minimizable}, got {controls:?}"
                );
            }
            Ok(())
        })?
    }

    #[test]
    fn zoom_is_ignored_for_a_fixed_size_window() -> anyhow::Result<()> {
        use anyhow::ensure;
        use gpui::{AppContext, Empty, WindowBounds, WindowOptions};

        let _desktop = private_desktop()?;
        inspect_window(WindowBounds::Windowed, None, async |cx, _, initial| {
            for (is_resizable, visible) in
                [(true, true), (true, false), (false, true), (false, false)]
            {
                let options = WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(initial)),
                    is_resizable,
                    show: false,
                    ..Default::default()
                };
                let window = cx.open_window(options, |_, cx| cx.new(|_| Empty)).await?;
                let mut cx = window.update(cx, |_, window, cx| window.to_async(cx))?;
                let hwnd = cx.update(|window, _| window_hwnd(window))?;
                if visible {
                    update_and_wait(&mut cx, |window| window.activate_window()).await;
                }
                update_and_wait(&mut cx, |window| window.zoom_window()).await;
                if !visible {
                    update_and_wait(&mut cx, |window| window.activate_window()).await;
                }
                minimized_after_pending_shows(hwnd);
                let maximized = cx.update(|window, _| window.is_maximized())?;
                ensure!(
                    maximized == is_resizable,
                    "resizable: {is_resizable}, visible: {visible}, maximized: {maximized}"
                );
            }
            Ok(())
        })?
    }

    #[test]
    fn visible_window_honors_each_zoom_in_one_update() -> anyhow::Result<()> {
        use anyhow::ensure;

        let _desktop = private_desktop()?;
        inspect_window(
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                update_and_wait(cx, |window| window.activate_window()).await;
                ensure!(cx.update(|window, _| window.is_visible() && !window.is_maximized())?);
                for (toggles, expected) in [(2, false), (1, true), (2, true), (1, false)] {
                    update_and_wait(cx, |window| {
                        for _ in 0..toggles {
                            window.zoom_window();
                        }
                    })
                    .await;
                    ensure!(!minimized_after_pending_shows(hwnd));
                    ensure!(cx.update(|window, _| window.is_maximized())? == expected);
                }
                Ok(())
            },
        )?
    }

    #[test]
    fn queued_zoom_keeps_a_pending_minimize() -> anyhow::Result<()> {
        use anyhow::ensure;

        let _desktop = private_desktop()?;
        inspect_window(
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                update_and_wait(cx, |window| window.activate_window()).await;
                let initial = cx.update(|window, _| window.window_bounds())?;
                let executor = cx.foreground_executor().clone();
                update_and_wait(cx, |window| {
                    window.minimize_window();
                    executor
                        .spawn(async move {
                            minimized_after_pending_shows(hwnd);
                        })
                        .detach();
                    window.zoom_window();
                    window.zoom_window();
                })
                .await;
                ensure!(minimized_after_pending_shows(hwnd));
                ensure!(cx.update(|window, _| window.window_bounds())? == initial);
                update_and_wait(cx, |window| window.zoom_window()).await;
                ensure!(!minimized_after_pending_shows(hwnd));
                ensure!(cx.update(|window, _| window.is_maximized())?);
                Ok(())
            },
        )?
    }

    #[test]
    fn activating_then_zooming_twice_restores_the_pre_minimize_state() -> anyhow::Result<()> {
        use anyhow::ensure;
        use gpui::WindowBounds::{Maximized, Windowed};

        let _desktop = private_desktop()?;
        for initial in [Windowed as fn(_) -> _, Maximized] {
            inspect_window(initial, None, async move |cx, hwnd, _| {
                update_and_wait(cx, |window| window.activate_window()).await;
                let state = |window: &gpui::Window| (window.is_maximized(), window.window_bounds());
                let before = cx.update(|window, _| state(window))?;
                update_and_wait(cx, |window| window.minimize_window()).await;
                ensure!(minimized_after_pending_shows(hwnd));

                let executor = cx.foreground_executor().clone();
                update_and_wait(cx, |window| {
                    window.activate_window();
                    window.zoom_window();
                    executor
                        .spawn(async move {
                            minimized_after_pending_shows(hwnd);
                        })
                        .detach();
                    window.zoom_window();
                })
                .await;
                ensure!(!minimized_after_pending_shows(hwnd));
                ensure!(cx.update(|window, _| state(window))? == before);
                Ok(())
            })??;
        }
        Ok(())
    }

    #[test]
    fn zoom_queued_after_entering_fullscreen_keeps_the_fullscreen_frame() -> anyhow::Result<()> {
        let _desktop = private_desktop()?;
        let (expected, actual) = inspect_window(
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                maximize(hwnd);
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                let expected = super::visible_frame_rect(hwnd).unwrap();
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                update_and_wait(cx, |window| {
                    window.toggle_fullscreen();
                    window.zoom_window();
                })
                .await;
                minimized_after_pending_shows(hwnd);
                (expected, super::visible_frame_rect(hwnd).unwrap())
            },
        )?;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn zoom_is_ignored_while_fullscreen() -> anyhow::Result<()> {
        let (before, restored) = inspect_window(
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let before = visible_frame(hwnd);
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                update_and_wait(cx, |window| window.zoom_window()).await;
                // Deliver the asynchronous show that a maximize would send.
                minimized_after_pending_shows(hwnd);
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                (before, visible_frame(hwnd))
            },
        )?;
        assert_eq!(restored, before);
        Ok(())
    }

    #[test]
    fn leaving_fullscreen_keeps_the_window_on_a_display() -> anyhow::Result<()> {
        use windows::Win32::{
            Graphics::Gdi::{MONITOR_DEFAULTTONULL, MonitorFromRect},
            UI::WindowsAndMessaging::GetWindowRect,
        };

        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let reachable = inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                let inner = platform.window_for_test(hwnd).unwrap();
                let Some(super::Restore::Fullscreen { style, mut frame }) =
                    inner.state.restore.get()
                else {
                    panic!("the window is not fullscreen");
                };
                // The monitor that held the windowed frame is disconnected.
                frame.bounds.origin.x = DevicePixels(20_000);
                inner
                    .state
                    .restore
                    .set(Some(super::Restore::Fullscreen { style, frame }));
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;

                let mut rect = super::RECT::default();
                // SAFETY: The test owns this live HWND, and `rect` outlives both calls.
                unsafe {
                    GetWindowRect(hwnd, &mut rect).unwrap();
                    !MonitorFromRect(&rect, MONITOR_DEFAULTTONULL).is_invalid()
                }
            },
        )?;
        assert!(reachable);
        Ok(())
    }

    #[test]
    fn resizing_a_background_window_keeps_it_in_the_background() -> anyhow::Result<()> {
        use super::{GetActiveWindow, SW_SHOWNA, SetActiveWindow, ShowWindow};
        use gpui::{Platform, WindowBounds, WindowKind};
        use std::rc::Rc;

        let _desktop = private_desktop()?;
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, background, _| {
                let active = open_on_private_desktop(cx, WindowKind::Normal).await?;
                // SAFETY: Both HWNDs belong to this test thread on a private desktop.
                unsafe {
                    let _ = ShowWindow(background, SW_SHOWNA);
                    let _ = SetActiveWindow(active);
                }
                let stack = platform.window_stack();
                anyhow::ensure!(stack.as_ref().map(Vec::len) == Some(2));
                anyhow::ensure!(stack.as_ref().unwrap()[1] == cx.window_handle());

                let requested = size(px(520.), px(360.));
                update_and_wait(cx, |window| window.resize(requested)).await;

                let (viewport, scale) =
                    cx.update(|window, _| (window.viewport_size(), window.scale_factor()))?;
                anyhow::ensure!(
                    viewport.to_device_pixels(scale) == requested.to_device_pixels(scale)
                );
                anyhow::ensure!(
                    platform.window_stack() == stack,
                    "resizing raised the window"
                );
                // SAFETY: GetActiveWindow only queries the calling thread.
                anyhow::ensure!(
                    unsafe { GetActiveWindow() } == active,
                    "resizing activated the window"
                );
                Ok(())
            },
        )?
    }

    #[test]
    fn maximized_window_restores_on_its_normal_display() -> anyhow::Result<()> {
        use gpui::{PlatformDisplay, WindowBounds};

        let Some((primary, other, expected)) = frame_on_second_display() else {
            eprintln!(
                "Skipping cross-display restore: requires a second display with its own coordinates"
            );
            return Ok(());
        };
        let (saved, actual, display, reopened, restored) =
            inspect_window(WindowBounds::Windowed, None, async move |cx, _, _| {
                let bounds = WindowBounds::Maximized(expected);
                let hwnd = reopen(cx, bounds, Some(other.id()), None).await;
                move_maximized(hwnd, primary);
                cx.foreground_executor().spawn(async {}).await;
                let saved = save(cx);
                restore(hwnd);
                cx.foreground_executor().spawn(async {}).await;
                let actual = visible_frame(hwnd);
                let display = save(cx).1;
                let hwnd = reopen(cx, saved.0, Some(saved.1), None).await;
                let reopened = save(cx);
                restore(hwnd);
                (saved, actual, display, reopened, visible_frame(hwnd))
            })?;
        assert_eq!(display, other.id());
        assert_eq!(saved.1, primary.id());
        assert!(matches!(saved.0, WindowBounds::Maximized(_)));
        assert_eq!(actual, expected.to_device_pixels(other.scale_factor()));
        assert_eq!(
            saved.0.get_bounds().to_device_pixels(other.scale_factor()),
            actual
        );
        assert_eq!(reopened, saved);
        assert_eq!(restored, actual);
        Ok(())
    }

    #[test]
    fn a_window_covers_the_display_its_restore_frame_is_on() -> anyhow::Result<()> {
        use gpui::{PlatformDisplay, WindowBounds};

        let Some((_, other, frame)) = frame_on_second_display() else {
            eprintln!("Skipping reopening: requires a second display with its own coordinates");
            return Ok(());
        };
        for state in [WindowBounds::Maximized, WindowBounds::Fullscreen] {
            let (reopened, restored) =
                inspect_window(WindowBounds::Windowed, None, async move |cx, _, _| {
                    let hwnd = reopen(cx, state(frame), None, None).await;
                    let reopened = save(cx);
                    if matches!(reopened.0, WindowBounds::Maximized(_)) {
                        restore(hwnd);
                    } else {
                        update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                    }
                    (reopened, visible_frame(hwnd))
                })?;
            let scale = other.scale_factor();
            assert_eq!(reopened.1, other.id());
            assert_eq!(
                std::mem::discriminant(&reopened.0),
                std::mem::discriminant(&state(frame))
            );
            assert_eq!(
                reopened.0.get_bounds().to_device_pixels(scale),
                frame.to_device_pixels(scale)
            );
            assert_eq!(restored, frame.to_device_pixels(scale));
        }
        Ok(())
    }

    /// The primary display, another one and a frame on that one. With different scales, the frame
    /// can have coordinates of the primary display too, which is no use here.
    fn frame_on_second_display() -> Option<(
        super::WindowsDisplay,
        super::WindowsDisplay,
        Bounds<gpui::Pixels>,
    )> {
        use super::WindowsDisplay;
        use gpui::PlatformDisplay;

        let primary = WindowsDisplay::primary_monitor()?;
        let other = WindowsDisplay::displays()
            .into_iter()
            .find(|display| display.id() != primary.id())?;
        let other = WindowsDisplay::new(other.id())?;
        let frame = Bounds::new(
            other.visible_bounds().origin + point(px(200.), px(100.)),
            size(px(400.), px(300.)),
        );
        (!primary.check_given_bounds(frame)).then_some((primary, other, frame))
    }

    #[test]
    fn small_native_frame_uses_the_actual_client_size() -> anyhow::Result<()> {
        use gpui::{TitlebarOptions, WindowBounds};

        let (viewport, client, reported, frame) = inspect_window(
            |mut initial| {
                initial.size.height = px(20.);
                WindowBounds::Windowed(initial)
            },
            Some(TitlebarOptions::default()),
            async |cx, hwnd, _| {
                let mut client = super::RECT::default();
                // SAFETY: The test window is alive and client is a writable RECT.
                unsafe { super::GetClientRect(hwnd, &mut client) }.unwrap();
                cx.update(|window, _| {
                    let scale = window.scale_factor();
                    (
                        window.viewport_size().to_device_pixels(scale),
                        size(DevicePixels(client.right), DevicePixels(client.bottom)),
                        window.bounds().to_device_pixels(scale),
                        visible_frame(hwnd),
                    )
                })
                .unwrap()
            },
        )?;
        assert_eq!(viewport, client);
        assert_eq!(reported, frame);
        Ok(())
    }

    #[test]
    fn fullscreen_refreshes_the_frame_without_a_client_resize() -> anyhow::Result<()> {
        if crate::util::windows_build_number() < 22000 {
            return Ok(());
        }
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let (monitor, requested, before, fullscreen, restored, notifications) = inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                let monitor = platform
                    .window_for_test(hwnd)
                    .unwrap()
                    .state
                    .display
                    .get()
                    .physical_bounds();
                let requested =
                    monitor.dilate(DevicePixels(super::visible_frame_thickness(hwnd).unwrap()));
                update_and_wait(cx, |window| {
                    window.set_bounds(requested.to_pixels(window.scale_factor()), None)
                })
                .await;
                let snapshot = |window: &mut gpui::Window, _: &mut gpui::App| {
                    let scale = window.scale_factor();
                    (
                        window.viewport_size().to_device_pixels(scale),
                        window.bounds().to_device_pixels(scale),
                        visible_frame(hwnd),
                    )
                };
                let before = cx.update(snapshot).unwrap();
                let observations = observe_bounds(cx, |window| {
                    window.bounds().to_device_pixels(window.scale_factor())
                });
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                let fullscreen = cx.update(snapshot).unwrap();
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                let restored = cx.update(snapshot).unwrap();
                let notifications = observations.update(cx, |events, _| std::mem::take(events));
                (
                    monitor,
                    requested,
                    before,
                    fullscreen,
                    restored,
                    notifications,
                )
            },
        )?;
        assert_eq!(before, (monitor.size, requested, requested));
        assert_eq!(fullscreen, (monitor.size, monitor, monitor));
        assert_eq!(restored, before);
        assert_eq!(notifications, [monitor, requested]);
        Ok(())
    }

    #[test]
    fn dpi_change_keeps_a_fullscreen_window_on_its_monitor() -> anyhow::Result<()> {
        use windows::Win32::UI::{
            HiDpi::GetDpiForWindow,
            WindowsAndMessaging::{GetWindowRect, SendMessageW, WM_DPICHANGED},
        };

        let _desktop = private_desktop()?;
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let (monitor, window) = inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                let inner = platform.window_for_test(hwnd).unwrap();
                let monitor = inner.state.display.get().physical_bounds();
                // When the display scale doubles, Windows suggests a window twice the size.
                let suggested = super::screen_rect(Bounds::new(
                    monitor.origin,
                    size(
                        monitor.size.width + monitor.size.width,
                        monitor.size.height + monitor.size.height,
                    ),
                ));
                let mut window = super::RECT::default();
                // SAFETY: The test owns this live HWND, and both rectangles outlive the calls.
                unsafe {
                    let dpi = GetDpiForWindow(hwnd) as usize * 2;
                    SendMessageW(
                        hwnd,
                        WM_DPICHANGED,
                        Some(super::WPARAM(dpi | (dpi << 16))),
                        Some(super::LPARAM(&suggested as *const _ as isize)),
                    );
                    GetWindowRect(hwnd, &mut window).unwrap();
                }
                (monitor, super::rect_bounds(window))
            },
        )?;
        assert_eq!(window, monitor);
        Ok(())
    }

    #[test]
    fn content_keeps_its_logical_size_when_the_scale_changes() -> anyhow::Result<()> {
        use windows::Win32::UI::{
            HiDpi::GetDpiForWindow,
            WindowsAndMessaging::{
                GetWindowRect, SendMessageW, WM_DPICHANGED, WM_GETDPISCALEDSIZE,
            },
        };

        for titlebar in [None, Some(gpui::TitlebarOptions::default())] {
            let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
            let (before, after) = inspect_window_on(
                platform.clone(),
                gpui::WindowBounds::Windowed,
                titlebar,
                async move |_, hwnd, _| {
                    let inner = platform.window_for_test(hwnd).unwrap();
                    let borders = &inner.state.border_offset;
                    if inner.hide_title_bar {
                        // As if the window came from a display where this border is thicker.
                        borders.set_top(borders.top_offset.get() + 4);
                    }
                    let window_rect = || {
                        let mut rect = super::RECT::default();
                        // SAFETY: The window is live, and `rect` outlives the call.
                        unsafe { GetWindowRect(hwnd, &mut rect).unwrap() };
                        rect
                    };
                    let content = || {
                        let window = super::rect_bounds(window_rect()).size;
                        size(
                            DevicePixels(window.width.0 - borders.width_offset.get()),
                            DevicePixels(window.height.0 - borders.height_offset.get()),
                        )
                    };
                    let before = content();
                    let mut rect = window_rect();
                    let mut scaled = super::SIZE {
                        cx: rect.right - rect.left,
                        cy: rect.bottom - rect.top,
                    };
                    // SAFETY: Each message is handled before its argument goes out of scope.
                    unsafe {
                        let dpi = GetDpiForWindow(hwnd) as usize * 2;
                        let handled = SendMessageW(
                            hwnd,
                            WM_GETDPISCALEDSIZE,
                            Some(super::WPARAM(dpi)),
                            Some(super::LPARAM(&raw mut scaled as isize)),
                        );
                        // Otherwise Windows scales the window with its borders.
                        if handled.0 == 0 {
                            scaled.cx *= 2;
                            scaled.cy *= 2;
                        }
                        rect.right = rect.left + scaled.cx;
                        rect.bottom = rect.top + scaled.cy;
                        SendMessageW(
                            hwnd,
                            WM_DPICHANGED,
                            Some(super::WPARAM(dpi | dpi << 16)),
                            Some(super::LPARAM(&raw const rect as isize)),
                        );
                    }
                    (before, content())
                },
            )?;
            assert_eq!(after, before.map(|side| DevicePixels(side.0 * 2)));
        }
        Ok(())
    }

    #[test]
    fn a_resize_updates_the_display_of_a_window() -> anyhow::Result<()> {
        use windows::Win32::{
            Graphics::Gdi::{MONITOR_DEFAULTTONULL, MonitorFromWindow},
            UI::WindowsAndMessaging::{SendMessageW, WM_SIZE},
        };

        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let (reported, actual) = inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |_, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                // A resize that keeps the top left corner moves most of the window
                // to another monitor and sends no `WM_MOVE`.
                let mut stale = inner.state.display.get();
                stale.handle = Default::default();
                inner.state.display.set(stale);
                // SAFETY: The test owns this live HWND.
                unsafe {
                    SendMessageW(hwnd, WM_SIZE, None, None);
                    (
                        inner.state.display.get().handle,
                        MonitorFromWindow(hwnd, MONITOR_DEFAULTTONULL),
                    )
                }
            },
        )?;
        assert_eq!(reported, actual);
        Ok(())
    }

    #[test]
    fn a_fullscreen_window_covers_the_monitor_it_moved_to() -> anyhow::Result<()> {
        use windows::Win32::UI::WindowsAndMessaging::{
            GetWindowRect, SWP_NOACTIVATE, SWP_NOZORDER, SetWindowPos,
        };

        let _desktop = private_desktop()?;
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let (monitor, moved) = inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                let inner = platform.window_for_test(hwnd).unwrap();
                let display = inner.state.display.get();
                let monitor = display.physical_bounds();
                // As if the window came from another monitor, which was smaller.
                let mut other = display;
                other.handle = Default::default();
                inner.state.display.set(other);
                let mut rect = super::RECT::default();
                // SAFETY: The test owns this live HWND on its private desktop.
                unsafe {
                    SetWindowPos(
                        hwnd,
                        None,
                        monitor.origin.x.0,
                        monitor.origin.y.0,
                        monitor.size.width.0 / 2,
                        monitor.size.height.0 / 2,
                        SWP_NOZORDER | SWP_NOACTIVATE,
                    )
                    .unwrap();
                }
                cx.foreground_executor().spawn(async {}).await;
                // SAFETY: As above, and `rect` is writable.
                unsafe { GetWindowRect(hwnd, &mut rect).unwrap() };
                (monitor, super::rect_bounds(rect))
            },
        )?;
        assert_eq!(moved, monitor);
        Ok(())
    }

    #[test]
    fn a_display_change_refits_a_fullscreen_window() -> anyhow::Result<()> {
        use windows::Win32::UI::WindowsAndMessaging::{
            GetWindowPlacement, GetWindowRect, SW_SHOWMINNOACTIVE, SW_SHOWNOACTIVATE,
            SWP_NOACTIVATE, SWP_NOZORDER, SendMessageW, SetWindowPlacement, SetWindowPos,
            ShowWindow, WINDOWPLACEMENT, WM_DISPLAYCHANGE,
        };

        let _desktop = private_desktop()?;
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let (monitor, open, restored) = inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, _| {
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                let inner = platform.window_for_test(hwnd).unwrap();
                let monitor = inner.state.display.get().physical_bounds();
                // What covered the display before its resolution grew.
                let outgrown = super::screen_rect(Bounds::new(
                    monitor.origin,
                    size(monitor.size.width / 2, monitor.size.height / 2),
                ));
                let window_bounds = || {
                    let mut rect = super::RECT::default();
                    // SAFETY: The test owns this live HWND, and `rect` is writable.
                    unsafe { GetWindowRect(hwnd, &mut rect).unwrap() };
                    super::rect_bounds(rect)
                };

                // SAFETY: The test owns this live HWND on its private desktop.
                unsafe {
                    SetWindowPos(
                        hwnd,
                        None,
                        outgrown.left,
                        outgrown.top,
                        outgrown.right - outgrown.left,
                        outgrown.bottom - outgrown.top,
                        SWP_NOZORDER | SWP_NOACTIVATE,
                    )
                    .unwrap();
                    SendMessageW(hwnd, WM_DISPLAYCHANGE, None, None);
                }
                cx.foreground_executor().spawn(async {}).await;
                let open = window_bounds();

                // A minimized window comes back with the rect it had before.
                // SAFETY: The test owns this live HWND, and `placement` outlives the calls.
                unsafe {
                    let _ = ShowWindow(hwnd, SW_SHOWMINNOACTIVE);
                    let mut placement = WINDOWPLACEMENT {
                        length: size_of::<WINDOWPLACEMENT>() as u32,
                        ..Default::default()
                    };
                    GetWindowPlacement(hwnd, &mut placement).unwrap();
                    placement.showCmd = SW_SHOWMINNOACTIVE.0 as u32;
                    placement.rcNormalPosition = outgrown;
                    SetWindowPlacement(hwnd, &placement).unwrap();
                    SendMessageW(hwnd, WM_DISPLAYCHANGE, None, None);
                }
                cx.foreground_executor().spawn(async {}).await;
                // SAFETY: The test owns this live HWND on its private desktop.
                let _ = unsafe { ShowWindow(hwnd, SW_SHOWNOACTIVATE) };
                cx.foreground_executor().spawn(async {}).await;

                (monitor, open, window_bounds())
            },
        )?;
        assert_eq!(open, monitor, "while the window is open");
        assert_eq!(restored, monitor, "after restoring from minimized");
        Ok(())
    }

    #[test]
    fn restore_frame_fits_between_the_taskbar_and_the_display_edge() {
        use gpui::WindowBounds;

        let display = super::WindowsDisplay::primary_monitor().unwrap();
        let missing = Bounds::new(
            point(px(-100_000.), px(-100_000.)),
            size(px(400.), px(300.)),
        );
        for top in [0., 48.] {
            let work = Bounds::new(point(px(-1920.), px(top)), size(px(1920.), px(1032.)));
            let target = display.with_visible_bounds(work);
            let expected = Bounds::new(point(px(-1728.), px(top)), size(px(1536.), px(1032.)));
            for saved in [
                WindowBounds::Windowed(missing),
                WindowBounds::Maximized(missing),
                WindowBounds::Fullscreen(missing),
            ] {
                let (_, _, frame) = super::restore_bounds(None, target, saved);
                assert_eq!(frame, expected.to_device_pixels(target.scale_factor()));
            }
        }
    }

    #[test]
    fn a_saved_frame_above_the_screen_opens_with_its_title_bar_on_it() -> anyhow::Result<()> {
        let (top, work_top) = inspect_window(
            |mut frame| {
                frame.origin.y = px(-40.);
                gpui::WindowBounds::Windowed(frame)
            },
            None,
            async move |cx, _, _| {
                cx.update(|window, cx| {
                    let work = cx.primary_display().unwrap().visible_bounds();
                    (window.bounds().top(), work.top())
                })
                .unwrap()
            },
        )?;
        assert_eq!(top, work_top);
        Ok(())
    }

    #[test]
    fn a_closed_dialog_enables_its_owner_before_it_hides() -> anyhow::Result<()> {
        use super::{IsWindowEnabled, SW_SHOWNA, SetActiveWindow, ShowWindow};
        use gpui::{AppContext, Empty, WindowBounds, WindowKind, WindowOptions};

        let _desktop = private_desktop()?;
        inspect_window(WindowBounds::Windowed, None, async move |cx, owner, _| {
            let open = |cx: &mut gpui::AsyncWindowContext| {
                let options = WindowOptions {
                    show: false,
                    kind: WindowKind::Dialog,
                    ..Default::default()
                };
                cx.open_window(options, |_, cx| cx.new(|_| Empty))
            };
            // SAFETY: The owner belongs to this thread on a private desktop.
            unsafe {
                let _ = ShowWindow(owner, SW_SHOWNA);
                let _ = SetActiveWindow(owner);
            }
            let first = open(cx).await?;
            let second = open(cx).await?;
            // SAFETY: The test owns this live HWND.
            let enabled = || unsafe { IsWindowEnabled(owner) }.as_bool();
            anyhow::ensure!(!enabled());
            second.update(cx, |_, window, _| window.remove_window())?;
            anyhow::ensure!(!enabled(), "another dialog still blocks the owner");
            first.update(cx, |_, window, _| window.remove_window())?;
            anyhow::ensure!(enabled(), "the owner is disabled while the dialog hides");
            Ok(())
        })?
    }

    #[test]
    fn disconnected_display_falls_back_to_the_work_area() -> anyhow::Result<()> {
        let (actual, expected) = inspect_window(
            |mut frame| {
                frame.origin = point(px(-100_000.), px(-100_000.));
                gpui::WindowBounds::Windowed(frame)
            },
            None,
            async move |cx, _, _| {
                cx.update(|window, cx| {
                    let work = cx.primary_display().unwrap().visible_bounds();
                    let size = gpui::DEFAULT_WINDOW_SIZE.min(&work.size);
                    let scale = window.scale_factor();
                    (
                        window.bounds().to_device_pixels(scale),
                        Bounds::centered_at(work.center(), size).to_device_pixels(scale),
                    )
                })
                .unwrap()
            },
        )?;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[test]
    fn bounds_that_overlap_a_display_are_accepted_when_their_center_is_outside()
    -> anyhow::Result<()> {
        use super::WindowsDisplay;
        use gpui::PlatformDisplay;

        if WindowsDisplay::displays().len() != 1 {
            return Ok(());
        }
        let Some(display) = WindowsDisplay::primary_monitor() else {
            return Ok(());
        };
        let display_bounds = display.bounds();
        // The center is outside the display, but the right 50 logical pixels overlap it.
        let bounds = Bounds::new(
            point(
                display_bounds.origin.x - px(150.0),
                display_bounds.origin.y + px(10.0),
            ),
            size(px(200.0), px(50.0)),
        );
        assert!(display.check_given_bounds(bounds));
        Ok(())
    }

    #[test]
    fn settings_change_in_fullscreen_preserves_native_restore_frame() -> anyhow::Result<()> {
        use gpui::{TitlebarOptions, WindowBounds};
        use windows::Win32::UI::WindowsAndMessaging::{
            SPI_SETNONCLIENTMETRICS, SendMessageW, WM_SETTINGCHANGE,
        };

        let (saved, bounds, frame, requested, scale) = inspect_window(
            WindowBounds::Windowed,
            Some(TitlebarOptions::default()),
            async |cx, hwnd, requested| {
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                // SAFETY: Notify only this test's live HWND. No system setting is changed.
                unsafe {
                    SendMessageW(
                        hwnd,
                        WM_SETTINGCHANGE,
                        Some(super::WPARAM(SPI_SETNONCLIENTMETRICS.0 as usize)),
                        None,
                    );
                }
                let saved = save(cx).0;
                update_and_wait(cx, |window| window.toggle_fullscreen()).await;
                cx.update(|window, _| {
                    (
                        saved,
                        window.window_bounds(),
                        visible_frame(hwnd),
                        requested,
                        window.scale_factor(),
                    )
                })
                .unwrap()
            },
        )?;
        let WindowBounds::Windowed(restored) = bounds else {
            panic!("expected windowed bounds, got {bounds:?}");
        };
        assert_eq!(frame, requested.to_device_pixels(scale));
        assert_eq!(saved, WindowBounds::Fullscreen(frame.to_pixels(scale)));
        assert_eq!(restored.to_device_pixels(scale), frame);
        Ok(())
    }

    #[test]
    fn system_keys_only_forward_native_window_commands() -> anyhow::Result<()> {
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            UI::{
                Input::KeyboardAndMouse::{VK_F10, VK_MENU, VK_SPACE},
                WindowsAndMessaging::{
                    SC_CLOSE, SC_KEYMENU, WM_SYSCHAR, WM_SYSCOMMAND, WM_SYSKEYUP,
                },
            },
        };

        let results = with_custom_title_bar(|_, hwnd, _, platform| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let input = inner.state.callbacks.input.take();
            let alt_char = 0x2000_0001;
            let key_up = 0xc000_0001u32 as isize;
            let space = VK_SPACE.0 as usize;
            let menu = SC_KEYMENU as usize;
            let results = [
                (WM_SYSCHAR, 'v' as usize, alt_char, Some(0)),
                (WM_SYSKEYUP, VK_MENU.0 as usize, key_up, Some(0)),
                (WM_SYSKEYUP, VK_F10.0 as usize, key_up, Some(0)),
                (WM_SYSCOMMAND, menu, 0, Some(0)),
                (WM_SYSCHAR, space, alt_char, None),
                (WM_SYSCOMMAND, menu, space as isize, None),
                (WM_SYSCOMMAND, SC_CLOSE as usize, 0, None),
            ]
            .map(|(msg, key, flags, expected)| {
                let result = inner.handle_msg(hwnd, msg, WPARAM(key), LPARAM(flags));
                (msg, key, result, expected)
            });
            inner.state.callbacks.input.replace(input);
            results
        })?;
        for (msg, key, result, expected) in results {
            assert_eq!(result, expected, "message {msg:#x}, wParam {key:#x}");
        }
        Ok(())
    }

    #[test]
    fn interactive_move_and_resize_post_native_hit_targets() -> anyhow::Result<()> {
        use crate::messages::WM_GPUI_START_WINDOW_DRAG;
        use gpui::ResizeEdge;
        use windows::Win32::UI::WindowsAndMessaging::{
            HTBOTTOM, HTBOTTOMLEFT, HTBOTTOMRIGHT, HTCAPTION, HTLEFT, HTRIGHT, HTTOP, HTTOPLEFT,
            HTTOPRIGHT, MSG, PM_REMOVE, PeekMessageW,
        };

        with_custom_title_bar(|window, hwnd, _, _| {
            let request = || {
                let mut msg = MSG::default();
                // SAFETY: Remove only this window's posted request, without entering a modal loop.
                unsafe {
                    PeekMessageW(
                        &mut msg,
                        Some(hwnd),
                        WM_GPUI_START_WINDOW_DRAG,
                        WM_GPUI_START_WINDOW_DRAG,
                        PM_REMOVE,
                    )
                }
                .as_bool()
                .then_some(msg.lParam.0 as u32)
            };
            window.start_window_move();
            anyhow::ensure!(request() == Some(HTCAPTION), "missing move request");
            for (edge, hit) in [
                (ResizeEdge::Top, HTTOP),
                (ResizeEdge::TopRight, HTTOPRIGHT),
                (ResizeEdge::Right, HTRIGHT),
                (ResizeEdge::BottomRight, HTBOTTOMRIGHT),
                (ResizeEdge::Bottom, HTBOTTOM),
                (ResizeEdge::BottomLeft, HTBOTTOMLEFT),
                (ResizeEdge::Left, HTLEFT),
                (ResizeEdge::TopLeft, HTTOPLEFT),
            ] {
                window.start_window_resize(edge);
                anyhow::ensure!(request() == Some(hit), "wrong resize request for {edge:?}");
            }
            Ok(())
        })?
    }

    #[test]
    fn every_quick_title_bar_press_reaches_the_app() -> anyhow::Result<()> {
        use gpui::{DispatchEventResult, MouseButton, PlatformInput};
        use std::{cell::RefCell, rc::Rc};
        use windows::Win32::{
            Foundation::WPARAM,
            UI::WindowsAndMessaging::{
                HTCAPTION, SendMessageW, WM_NCMBUTTONDBLCLK, WM_NCMBUTTONDOWN, WM_NCMBUTTONUP,
                WM_NCRBUTTONDBLCLK, WM_NCRBUTTONDOWN, WM_NCRBUTTONUP,
            },
        };

        let events = with_custom_title_bar(|_, hwnd, _, platform| {
            let inner = platform.window_for_test(hwnd).unwrap();
            let events = Rc::new(RefCell::new(Vec::new()));
            inner.state.callbacks.input.set(Box::new({
                let events = events.clone();
                move |event| {
                    match event {
                        PlatformInput::MouseDown(event) => {
                            events.borrow_mut().push(("down", event.button))
                        }
                        PlatformInput::MouseUp(event) => {
                            events.borrow_mut().push(("up", event.button))
                        }
                        _ => {}
                    }
                    // Taking the event keeps the window menu closed.
                    DispatchEventResult {
                        propagate: false,
                        default_prevented: true,
                    }
                }
            }));
            // Windows reports the second of two quick presses as a double click.
            for message in [
                WM_NCRBUTTONDOWN,
                WM_NCRBUTTONUP,
                WM_NCRBUTTONDBLCLK,
                WM_NCRBUTTONUP,
                WM_NCMBUTTONDOWN,
                WM_NCMBUTTONUP,
                WM_NCMBUTTONDBLCLK,
                WM_NCMBUTTONUP,
            ] {
                // SAFETY: These mouse messages carry coordinates, not pointers.
                unsafe { SendMessageW(hwnd, message, Some(WPARAM(HTCAPTION as usize)), None) };
            }
            events.take()
        })?;
        let click = |button| [("down", button), ("up", button)];
        assert_eq!(
            events,
            [
                click(MouseButton::Right),
                click(MouseButton::Right),
                click(MouseButton::Middle),
                click(MouseButton::Middle),
            ]
            .concat()
        );
        Ok(())
    }

    #[test]
    fn custom_caption_requests_the_window_menu_at_the_release_point() -> anyhow::Result<()> {
        use crate::messages::WM_GPUI_SHOW_WINDOW_MENU;
        use crate::util::HiLoWord;
        use gpui::DispatchEventResult;
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            UI::WindowsAndMessaging::{
                HTCAPTION, MSG, PM_REMOVE, PeekMessageW, SendMessageW, WM_NCRBUTTONDOWN,
                WM_NCRBUTTONUP,
            },
        };

        let (consumed, prevented, unhandled, explicit, expected) =
            with_custom_title_bar(|window, hwnd, _, platform| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let request = || {
                    let mut msg = MSG::default();
                    // SAFETY: Inspect only this window's posted request, without entering a modal loop.
                    unsafe {
                        PeekMessageW(
                            &mut msg,
                            Some(hwnd),
                            WM_GPUI_SHOW_WINDOW_MENU,
                            WM_GPUI_SHOW_WINDOW_MENU,
                            PM_REMOVE,
                        )
                    }
                    .as_bool()
                    .then_some((
                        i32::from(msg.lParam.signed_loword()),
                        i32::from(msg.lParam.signed_hiword()),
                    ))
                };
                let click = |result: DispatchEventResult| {
                    inner
                        .state
                        .callbacks
                        .input
                        .set(Box::new(move |_| result.clone()));
                    let caption = Some(WPARAM(HTCAPTION as usize));
                    // SAFETY: Both mouse messages carry coordinates, not pointers.
                    unsafe {
                        SendMessageW(hwnd, WM_NCRBUTTONDOWN, caption, Some(LPARAM(0x0010_fffc)));
                        SendMessageW(hwnd, WM_NCRBUTTONUP, caption, Some(LPARAM(0x0011_fffd)));
                    }
                    request()
                };
                let consumed = click(DispatchEventResult::default());
                let prevented = click(DispatchEventResult {
                    propagate: true,
                    default_prevented: true,
                });
                let unhandled = click(DispatchEventResult {
                    propagate: true,
                    default_prevented: false,
                });
                window.show_window_menu(point(px(32.), px(16.)));
                let offset = size(px(32.), px(16.)).to_device_pixels(window.scale_factor());
                // The position is relative to the client area, inside the visible frame.
                let mut client_origin = super::POINT::default();
                // SAFETY: The window is alive and the point is a valid out-parameter.
                assert!(unsafe { super::ClientToScreen(hwnd, &mut client_origin) }.as_bool());
                let expected = (
                    client_origin.x + offset.width.0,
                    client_origin.y + offset.height.0,
                );
                (consumed, prevented, unhandled, request(), expected)
            })?;
        assert_eq!(consumed, None);
        assert_eq!(prevented, None);
        assert_eq!(unhandled, Some((-3, 17)));
        assert_eq!(explicit, Some(expected));
        Ok(())
    }

    #[test]
    fn native_system_menu_disables_move_for_immovable_windows() -> anyhow::Result<()> {
        use gpui::{AppContext, Empty, WindowBounds, WindowOptions};
        use windows::Win32::{
            Foundation::{HWND, LPARAM, WPARAM},
            UI::{
                Input::KeyboardAndMouse::SetActiveWindow,
                WindowsAndMessaging::{
                    EndMenu, GUI_SYSTEMMENUMODE, GUITHREADINFO, GetGUIThreadInfo, GetMenuState,
                    GetSystemMenu, GetWindowThreadProcessId, KillTimer, MF_BYCOMMAND, MF_DISABLED,
                    MF_GRAYED, SC_KEYMENU, SC_MOVE, SC_SIZE, SW_SHOW, SendMessageW, SetTimer,
                    ShowWindow, WM_SYSCOMMAND,
                },
            },
        };

        thread_local! {
            static COMMANDS: Cell<Option<[u32; 2]>> = const { Cell::new(None) };
        }

        unsafe extern "system" fn read_menu(hwnd: HWND, _: u32, timer: usize, _: u32) {
            let mut info = GUITHREADINFO {
                cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
                ..Default::default()
            };
            // SAFETY: The timer runs on the test window's thread with a live HWND.
            unsafe {
                let _ = KillTimer(Some(hwnd), timer);
                let thread = GetWindowThreadProcessId(hwnd, None);
                if GetGUIThreadInfo(thread, &mut info).is_ok()
                    && info.flags.contains(GUI_SYSTEMMENUMODE)
                    && info.hwndMenuOwner == hwnd
                {
                    let menu = GetSystemMenu(hwnd, false);
                    COMMANDS.set(Some(
                        [SC_MOVE, SC_SIZE].map(|command| GetMenuState(menu, command, MF_BYCOMMAND)),
                    ));
                }
                let _ = EndMenu();
            }
        }

        let _desktop = private_desktop()?;
        inspect_window(WindowBounds::Windowed, None, async |cx, _, _| {
            for is_movable in [true, false] {
                let handle = cx
                    .open_window(
                        WindowOptions {
                            is_movable,
                            show: false,
                            ..Default::default()
                        },
                        |_, cx| cx.new(|_| Empty),
                    )
                    .await?;
                let hwnd = handle.update(cx, |_, window, _| window_hwnd(window))?;
                COMMANDS.set(None);
                // SAFETY: This operates on the test window outside its GPUI update.
                unsafe {
                    let _ = ShowWindow(hwnd, SW_SHOW);
                    let _ = SetActiveWindow(hwnd);
                    let timer = SetTimer(Some(hwnd), 42, 20, Some(read_menu));
                    anyhow::ensure!(timer != 0, "could not install the menu observer");
                    SendMessageW(
                        hwnd,
                        WM_SYSCOMMAND,
                        Some(WPARAM(SC_KEYMENU as usize)),
                        Some(LPARAM(0x20)),
                    );
                    let _ = KillTimer(Some(hwnd), timer);
                }
                let [move_state, size_state] = COMMANDS
                    .take()
                    .context("the native system menu was not visible")?;
                let disabled = (MF_DISABLED | MF_GRAYED).0;
                anyhow::ensure!(size_state & disabled == 0, "Size should remain enabled");
                anyhow::ensure!(move_state != u32::MAX, "Move should be present");
                anyhow::ensure!(
                    (move_state & disabled == 0) == is_movable,
                    "Move has incorrect enabled state for is_movable={is_movable}: {move_state:#x}"
                );
            }
            Ok(())
        })?
    }

    #[test]
    fn dark_mode_follows_system_theme_without_an_appearance_callback() -> anyhow::Result<()> {
        use gpui::{Platform as _, TitlebarOptions, WindowAppearance, WindowBounds};
        use std::rc::Rc;
        use windows::Win32::{
            Foundation::LPARAM,
            Graphics::Dwm::{
                DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWINDOWATTRIBUTE, DwmGetWindowAttribute,
            },
            UI::WindowsAndMessaging::{SendMessageW, WM_SETTINGCHANGE},
        };
        use windows::core::{BOOL, w};

        let build = crate::util::windows_build_number();
        let attribute = match build {
            ..17763 => return Ok(()),
            17763..18985 => DWMWINDOWATTRIBUTE(19),
            18985.. => DWMWA_USE_IMMERSIVE_DARK_MODE,
        };
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            Some(TitlebarOptions::default()),
            async move |_, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let dark = crate::util::system_appearance()? == WindowAppearance::Dark;
                let read_frame = || -> windows::core::Result<bool> {
                    let mut value = BOOL::default();
                    // SAFETY: The live window's dark mode attribute writes one BOOL.
                    unsafe {
                        DwmGetWindowAttribute(
                            hwnd,
                            attribute,
                            (&raw mut value).cast(),
                            std::mem::size_of::<BOOL>() as u32,
                        )?;
                    }
                    Ok(value.as_bool())
                };
                anyhow::ensure!(read_frame()? == dark, "incorrect initial frame");

                inner.state.callbacks.appearance_changed.take();
                let opposite = if dark {
                    WindowAppearance::Light
                } else {
                    WindowAppearance::Dark
                };
                platform.set_window_appearance(Some(opposite));
                anyhow::ensure!(
                    platform.window_appearance() == opposite,
                    "app ignored override"
                );
                anyhow::ensure!(
                    inner.state.appearance.get() == opposite,
                    "window ignored override"
                );
                anyhow::ensure!(read_frame()? != dark, "could not set opposite frame");
                let notify_theme_change = || {
                    // SAFETY: The static setting name outlives the synchronous message.
                    unsafe {
                        SendMessageW(
                            hwnd,
                            WM_SETTINGCHANGE,
                            None,
                            Some(LPARAM(w!("ImmersiveColorSet").as_ptr() as isize)),
                        );
                    }
                };
                notify_theme_change();
                anyhow::ensure!(
                    read_frame()? != dark,
                    "system change overrode app appearance"
                );
                platform.set_window_appearance(None);
                anyhow::ensure!(inner.state.appearance.get() == crate::util::system_appearance()?);
                anyhow::ensure!(
                    read_frame()? == dark,
                    "frame did not resume tracking the system"
                );
                inner.state.appearance.set(opposite);
                super::configure_dwm_dark_mode(hwnd, opposite, build);
                notify_theme_change();
                anyhow::ensure!(read_frame()? == dark, "frame did not follow theme change");
                Ok(())
            },
        )?
    }

    #[test]
    fn mica_is_opaque_before_windows_11_22h2() {
        use gpui::WindowBackgroundAppearance::{MicaAltBackdrop, MicaBackdrop, Opaque};
        use windows::Win32::Foundation::HWND;

        for mica in [MicaBackdrop, MicaAltBackdrop] {
            let current = Cell::new(Opaque);
            super::apply_background_appearance(HWND::default(), 19045, &current, mica).unwrap();
            assert_eq!(current.get(), Opaque);
        }
    }

    #[test]
    fn leaving_mica_clears_the_window_backdrop() -> anyhow::Result<()> {
        use gpui::WindowBackgroundAppearance::{MicaBackdrop, Opaque};
        use windows::Win32::Graphics::Dwm::{
            DWM_SYSTEMBACKDROP_TYPE, DWMSBT_MAINWINDOW, DWMSBT_NONE, DWMWA_SYSTEMBACKDROP_TYPE,
            DwmGetWindowAttribute,
        };

        if crate::util::windows_build_number() < 22621 {
            return Ok(());
        }
        let (before, after) = with_custom_title_bar(|window, hwnd, _, _| {
            let backdrop = || -> windows::core::Result<_> {
                let mut value = DWM_SYSTEMBACKDROP_TYPE::default();
                // SAFETY: The live window's backdrop attribute writes one DWM_SYSTEMBACKDROP_TYPE.
                unsafe {
                    DwmGetWindowAttribute(
                        hwnd,
                        DWMWA_SYSTEMBACKDROP_TYPE,
                        (&raw mut value).cast(),
                        std::mem::size_of_val(&value) as u32,
                    )?;
                }
                Ok(value)
            };
            window.set_background_appearance(MicaBackdrop);
            let before = backdrop();
            window.set_background_appearance(Opaque);
            (before, backdrop())
        })?;
        assert_eq!(before?, DWMSBT_MAINWINDOW);
        assert_eq!(after?, DWMSBT_NONE);
        Ok(())
    }

    #[test]
    fn a_mica_request_below_build_22621_leaves_the_window_opaque() -> anyhow::Result<()> {
        use gpui::WindowBackgroundAppearance::{
            MicaAltBackdrop, MicaBackdrop, Opaque, Transparent,
        };

        let reported = with_custom_title_bar(|_, hwnd, _, platform| {
            let state = &platform
                .window_for_test(hwnd)
                .unwrap()
                .state
                .background_appearance;
            [MicaBackdrop, MicaAltBackdrop, Transparent].map(|requested| {
                super::apply_background_appearance(hwnd, 19045, state, requested).unwrap();
                state.get()
            })
        })?;
        assert_eq!(reported, [Opaque, Opaque, Transparent]);
        Ok(())
    }

    #[test]
    fn failed_backdrop_clear_keeps_mica_for_retry() {
        use gpui::WindowBackgroundAppearance::{MicaBackdrop, Transparent};
        use windows::Win32::Foundation::HWND;

        let current = Cell::new(MicaBackdrop);
        let result =
            super::apply_background_appearance(HWND::default(), 22621, &current, Transparent);
        assert!(result.is_err());
        assert_eq!(current.get(), MicaBackdrop);
    }

    #[test]
    fn test_system_backdrop_transitions() {
        use gpui::WindowBackgroundAppearance::*;
        use windows::Win32::Graphics::Dwm::{DWMSBT_MAINWINDOW, DWMSBT_NONE, DWMSBT_TABBEDWINDOW};

        let ordinary = [Opaque, Transparent, Blurred];
        let mica = [MicaBackdrop, MicaAltBackdrop];
        for previous in ordinary.into_iter().chain(mica) {
            assert_eq!(
                system_backdrop(previous, MicaBackdrop),
                Some(DWMSBT_MAINWINDOW)
            );
            assert_eq!(
                system_backdrop(previous, MicaAltBackdrop),
                Some(DWMSBT_TABBEDWINDOW)
            );
        }
        for next in ordinary {
            for previous in mica {
                assert_eq!(system_backdrop(previous, next), Some(DWMSBT_NONE));
            }
            for previous in ordinary {
                assert_eq!(system_backdrop(previous, next), None);
            }
        }
    }

    #[cfg(feature = "d3d11")]
    #[test]
    fn maximized_window_stays_maximized_when_launched_from_the_shell() -> anyhow::Result<()> {
        use gpui::{AppContext, Application, Empty, WindowBounds, WindowOptions};
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        use std::{os::windows::process::CommandExt, process::Command, rc::Rc};
        use windows::{
            Win32::{
                Foundation::{GENERIC_ALL, HWND},
                System::StationsAndDesktops::{
                    CreateDesktopW, DESKTOP_CONTROL_FLAGS, SetThreadDesktop,
                },
                UI::WindowsAndMessaging::{
                    IsWindowVisible, IsZoomed, PostQuitMessage, SW_SHOWNORMAL,
                },
            },
            core::w,
        };

        const CHILD_ENV: &str = "GPUI_TEST_MAXIMIZED_SHELL_LAUNCH";
        if std::env::var_os(CHILD_ENV).is_none() {
            // Only a process's first `ShowWindow` call uses the show command its
            // launcher supplied, so open the window in a process of its own.
            #[allow(
                clippy::disallowed_methods,
                reason = "the test thread has nothing else to do while the child runs"
            )]
            let output = Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "window::tests::maximized_window_stays_maximized_when_launched_from_the_shell",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .show_window(SW_SHOWNORMAL.0 as u16)
                .output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "child failed\nstdout:\n{stdout}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stderr),
            );
            return Ok(());
        }

        // Showing the window activates it. Use a separate desktop so it doesn't
        // take activation from windows in tests that run at the same time.
        // SAFETY: This thread has no windows yet, and the desktop handle stays
        // open until the process exits.
        unsafe {
            let desktop = CreateDesktopW(
                w!("gpui-test-maximized-shell-launch"),
                None,
                None,
                DESKTOP_CONTROL_FLAGS(0),
                GENERIC_ALL.0,
                None,
            )?;
            SetThreadDesktop(desktop)?;
        }

        let maximized = Rc::new(Cell::new(None));
        let headless = Rc::new(Cell::new(false));
        Application::with_platform(Rc::new(crate::WindowsPlatform::new(false)?)).run({
            let maximized = maximized.clone();
            let headless = headless.clone();
            move |cx| {
                if cx.graphical_environment().is_none() {
                    headless.set(true);
                    cx.quit();
                    return;
                }
                let bounds = Bounds::centered(None, size(px(400.), px(300.)), cx);
                let options = WindowOptions {
                    window_bounds: Some(WindowBounds::Maximized(bounds)),
                    ..Default::default()
                };
                let hwnd = Rc::new(Cell::new(HWND::default()));
                let window = cx.open_window(options, {
                    let hwnd = hwnd.clone();
                    move |window, cx| {
                        let RawWindowHandle::Win32(handle) =
                            HasWindowHandle::window_handle(window).unwrap().as_raw()
                        else {
                            unreachable!()
                        };
                        hwnd.set(HWND(handle.hwnd.get() as _));
                        cx.new(|_| Empty)
                    }
                });
                cx.spawn(async move |cx| {
                    if window.await.is_ok() {
                        let hwnd = hwnd.get();
                        // SAFETY: The window stays open until the app quits.
                        while !unsafe { IsWindowVisible(hwnd) }.as_bool() {
                            cx.background_executor()
                                .timer(Duration::from_millis(1))
                                .await;
                        }
                        // SAFETY: As above.
                        maximized.set(Some(unsafe { IsZoomed(hwnd) }.as_bool()));
                    }
                    // SAFETY: This is the test's own UI thread.
                    unsafe { PostQuitMessage(0) };
                })
                .detach();
            }
        });
        if !headless.get() {
            assert!(maximized.take().expect("window did not open"));
        }
        Ok(())
    }

    #[test]
    fn disconnected_monitor_preserves_the_restore_frames_capture_scale() {
        let bounds = Bounds::new(point(px(1200.), px(100.)), size(px(400.), px(300.)));
        let frame = super::RestoreFrame {
            bounds: bounds.to_device_pixels(2.),
            monitor: super::HMONITOR::default(),
            capture_scale: 2.,
        };
        assert_eq!(frame.logical(), bounds);
    }

    #[test]
    fn straddling_normal_placement_prefers_the_current_monitor_among_screen_candidates() {
        use super::{HMONITOR, MONITORINFO, RECT, WS_EX_APPWINDOW, WorkspaceOffset};

        let left = HMONITOR(1 as _);
        let primary = HMONITOR(2 as _);
        let info = |left, right, inset| {
            let screen = RECT {
                left,
                top: 0,
                right,
                bottom: 1080,
            };
            MONITORINFO {
                rcMonitor: screen,
                rcWork: RECT {
                    left: left + inset,
                    ..screen
                },
                ..Default::default()
            }
        };
        let monitors = [(primary, info(0, 3440, 43)), (left, info(-1920, 0, 0))];
        let resolve = |rect, current| {
            WorkspaceOffset::resolve(
                rect,
                WS_EX_APPWINDOW,
                current,
                monitors.into_iter(),
                |candidate| {
                    if candidate.left + candidate.right < 0 {
                        left
                    } else {
                        primary
                    }
                },
            )
        };
        let workspace = RECT {
            left: -363,
            top: 135,
            right: 297,
            bottom: 570,
        };
        let screen = RECT {
            left: -320,
            right: 340,
            ..workspace
        };
        assert_eq!(resolve(workspace, primary), Some((primary, screen)));
        assert_eq!(resolve(workspace, left), Some((left, workspace)));
        let remote = RECT {
            left: -1600,
            right: -1200,
            ..workspace
        };
        assert_eq!(resolve(remote, primary), Some((left, remote)));
    }

    #[test]
    fn normal_placement_uses_the_monitors_workspace_except_for_tool_windows() {
        use super::{MONITORINFO, RECT, WS_EX_APPWINDOW, WS_EX_TOOLWINDOW, WorkspaceOffset};

        let info = MONITORINFO {
            rcMonitor: RECT {
                left: -1920,
                top: -200,
                right: 0,
                bottom: 880,
            },
            rcWork: RECT {
                left: -1888,
                top: -160,
                right: 0,
                bottom: 880,
            },
            ..Default::default()
        };
        let screen = RECT {
            left: -1600,
            top: 100,
            right: -1200,
            bottom: 400,
        };
        let workspace = RECT {
            left: -1632,
            top: 60,
            right: -1232,
            bottom: 360,
        };
        let offset = WorkspaceOffset::new(WS_EX_APPWINDOW, &info);
        assert_eq!(offset.to_workspace(screen), workspace);
        assert_eq!(offset.to_screen(workspace), screen);
        let tool = WorkspaceOffset::new(WS_EX_TOOLWINDOW, &info);
        assert_eq!(tool.to_workspace(screen), screen);
        assert_eq!(tool.to_screen(screen), screen);
    }

    #[test]
    fn only_invisible_resize_borders_extend_beyond_the_requested_frame() {
        let frame = Bounds::new(point(px(100.), px(100.)), size(px(400.), px(300.)));
        for (scale, border, thickness, invisible) in [
            (1., border(16, 39, 8, 31), 1, 7),
            (1.5, border(24, 57, 12, 45), 2, 10),
            (2., border(32, 18, 16, 2), 2, 14),
        ] {
            let requested = frame.to_device_pixels(scale);
            let rect = border.window_rect_for_frame(requested, thickness);
            assert_eq!(rect.top, requested.top().0);
            assert_eq!(rect.left, requested.left().0 - invisible);
            assert_eq!(rect.right, requested.right().0 + invisible);
            assert_eq!(rect.bottom, requested.bottom().0 + invisible);
            assert_eq!(border.frame_for_window_rect(rect, thickness), requested);
        }
    }

    #[test]
    fn test_frame_sides_follow_the_real_client_offset() {
        // System title bar: the caption is all above the client area.
        assert_eq!(border(16, 39, 8, 31).sides(), (8, 31, 8, 8));
        // Frameless: the client top stays at the window top, the whole frame height is below.
        assert_eq!(border(16, 8, 8, 0).sides(), (8, 0, 8, 8));
        // Offsets outside the frame are clamped instead of producing negative sides.
        assert_eq!(border(16, 8, 20, -3).sides(), (16, 0, 0, 8));
    }

    #[test]
    fn move_only_file_drag_is_refused() -> anyhow::Result<()> {
        use super::{
            CF_HDROP, DROPEFFECT_MOVE, DROPEFFECT_NONE, DVASPECT_CONTENT, FORMATETC, IDataObject,
            IDropTarget, MK_LBUTTON, POINTL, SHCreateDataObject, STGMEDIUM, STGMEDIUM_0,
            TYMED_HGLOBAL, WindowsDragDropHandler,
        };

        let effects = with_custom_title_bar(|_, hwnd, _, platform| -> anyhow::Result<_> {
            let inner = platform.window_for_test(hwnd).unwrap();
            let target: IDropTarget = WindowsDragDropHandler::new(inner).into();
            let paths = FileDragPaths::new([(PathBuf::from(r"C:\Temp\file.txt"), false)]);
            let global = drop_files_global(&paths)?;
            let format = FORMATETC {
                cfFormat: CF_HDROP.0,
                ptd: std::ptr::null_mut(),
                dwAspect: DVASPECT_CONTENT.0,
                lindex: -1,
                tymed: TYMED_HGLOBAL.0 as _,
            };
            let medium = STGMEDIUM {
                tymed: TYMED_HGLOBAL.0 as _,
                u: STGMEDIUM_0 { hGlobal: *global },
                pUnkForRelease: std::mem::ManuallyDrop::new(None),
            };
            let mut effects = [DROPEFFECT_MOVE; 3];
            let position = POINTL { x: 64, y: 80 };
            // SAFETY: SetData takes ownership of the file list on success. Each effect is writable.
            unsafe {
                let data: IDataObject = SHCreateDataObject(None, None, None::<&IDataObject>)?;
                data.SetData(&format, &medium, true)?;
                std::mem::forget(global);
                target.DragEnter(&data, MK_LBUTTON, position, &mut effects[0])?;
                target.DragOver(MK_LBUTTON, position, &mut effects[1])?;
                target.Drop(&data, MK_LBUTTON, position, &mut effects[2])?;
            }
            Ok(effects)
        })??;
        assert_eq!(effects, [DROPEFFECT_NONE; 3]);
        Ok(())
    }

    #[test]
    fn test_drop_files_global_round_trips_paths() {
        let paths = FileDragPaths::new([
            (PathBuf::from(r"C:\Users\Public\Documents"), true),
            (PathBuf::from(r"C:\Temp\naïve file.txt"), false),
            (PathBuf::from("C:\\Temp\\bad\0name"), false),
            (PathBuf::from(r"C:\Temp\after skipped 🦀.txt"), false),
        ]);
        let global = drop_files_global(&paths).unwrap();
        let mut names = Vec::new();
        crate::clipboard::with_file_names(HDROP(global.0), |name| names.push(name));
        assert_eq!(
            names,
            [
                r"C:\Users\Public\Documents",
                r"C:\Temp\naïve file.txt",
                r"C:\Temp\after skipped 🦀.txt",
            ]
        );

        let only_invalid = FileDragPaths::new([(PathBuf::from("C:\\bad\0name"), false)]);
        assert!(drop_files_global(&only_invalid).is_err());
        assert!(drop_files_global(&FileDragPaths::default()).is_err());
    }

    #[test]
    fn dragged_text_is_offered_in_its_formats_and_as_plain_text() -> anyhow::Result<()> {
        use super::{
            DVASPECT_CONTENT, ExternalDragPayload, FORMATETC, TYMED_HGLOBAL, drag_data,
            drag_formats,
        };
        use gpui::TextDrag;
        use windows::Win32::System::{
            Memory::{GlobalLock, GlobalSize, GlobalUnlock},
            Ole::{CF_UNICODETEXT, ReleaseStgMedium},
        };

        assert!(drag_formats(&ExternalDragPayload::Text(TextDrag::default())).is_err());
        let text = TextDrag::new("one\ntwo").with_format("HTML Format", *b"<b>one</b>");
        let formats = drag_formats(&ExternalDragPayload::Text(text))?;
        let ids: Vec<_> = formats.iter().map(|&(id, _)| id).collect();
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[1], CF_UNICODETEXT.0 as u32);

        let data = drag_data(formats)?;
        let read = |id: u32| -> anyhow::Result<Vec<u8>> {
            let format = FORMATETC {
                cfFormat: id as u16,
                ptd: std::ptr::null_mut(),
                dwAspect: DVASPECT_CONTENT.0,
                lindex: -1,
                tymed: TYMED_HGLOBAL.0 as _,
            };
            // SAFETY: The medium holds a global that stays locked while its bytes are copied.
            unsafe {
                let mut medium = data.GetData(&format)?;
                let global = medium.u.hGlobal;
                let bytes = GlobalLock(global).cast::<u8>();
                anyhow::ensure!(!bytes.is_null(), "GlobalLock returned null");
                let copy = std::slice::from_raw_parts(bytes, GlobalSize(global)).to_vec();
                GlobalUnlock(global).ok();
                ReleaseStgMedium(&mut medium);
                Ok(copy)
            }
        };
        assert!(read(ids[0])?.starts_with(b"<b>one</b>"));
        let plain: Vec<u8> = "one\r\ntwo\0"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert!(read(ids[1])?.starts_with(&plain));
        Ok(())
    }

    #[test]
    fn drop_files_preserve_unpaired_surrogates() {
        use std::{ffi::OsString, os::windows::ffi::OsStringExt};

        // Windows file names can contain UTF-16 units that are not valid Unicode.
        let mut path = PathBuf::from(r"C:\Temp");
        path.push(OsString::from_wide(&[b'a' as u16, 0xd800, b'b' as u16]));
        let paths = FileDragPaths::new([(path.clone(), false)]);
        let global = drop_files_global(&paths).unwrap();
        let mut names = Vec::new();
        crate::clipboard::with_file_names(HDROP(global.0), |name| names.push(PathBuf::from(name)));
        assert_eq!(names, [path]);
    }

    #[test]
    fn test_drop_files_global_writes_paths_the_shell_can_open() {
        let paths = FileDragPaths::new([
            (PathBuf::from(r"\\?\C:\Temp\file.txt"), false),
            (PathBuf::from(r"\\?\UNC\server\share\file.txt"), false),
            (PathBuf::from("C:/Temp/folder"), true),
        ]);
        let global = drop_files_global(&paths).unwrap();
        let mut names = Vec::new();
        crate::clipboard::with_file_names(HDROP(global.0), |name| names.push(name));
        assert_eq!(
            names,
            [
                r"C:\Temp\file.txt",
                r"\\server\share\file.txt",
                r"C:\Temp\folder",
            ]
        );
    }

    #[test]
    fn test_double_click_interval() {
        // The presses are handled at once, as after a slow frame. Only their own time counts.
        let state = ClickState::new();
        state.double_click_interval.set(Duration::from_millis(500));
        let origin = point(DevicePixels(0), DevicePixels(0));
        for (button, time, expected) in [
            (MouseButton::Left, u32::MAX - 200, 1),
            (MouseButton::Right, u32::MAX - 100, 1),
            (MouseButton::Left, u32::MAX, 1),
            (MouseButton::Left, 100, 2),
            (MouseButton::Left, 800, 1),
            (MouseButton::Left, 1299, 2),
            (MouseButton::Left, 1799, 1),
            // 801 ms apart, although the clock starts again in between.
            (MouseButton::Left, u32::MAX, 1),
            (MouseButton::Left, 800, 1),
        ] {
            assert_eq!(state.update(button, origin, time), expected, "{time}");
        }
    }

    #[test]
    fn double_click_uses_the_system_rectangle() {
        for (width, height, dx, dy, expected) in [
            (4, 6, 3, 0, 1),
            (4, 6, -3, 0, 1),
            (4, 6, -2, -3, 2),
            (4, 6, 1, 2, 2),
            (4, 6, 2, 0, 1),
            (4, 6, 0, 3, 1),
            (4, 6, 0, -4, 1),
            (3, 1, 1, 0, 2),
            (3, 1, 0, 1, 1),
        ] {
            let state = ClickState::new();
            state.double_click_spatial_tolerance_width.set(width);
            state.double_click_spatial_tolerance_height.set(height);
            state.double_click_interval.set(Duration::MAX);
            let first = point(DevicePixels(-10), DevicePixels(10));
            let second = first + point(DevicePixels(dx), DevicePixels(dy));
            assert_eq!(state.update(MouseButton::Left, first, 0), 1);
            assert_eq!(
                state.update(MouseButton::Left, second, 0),
                expected,
                "{width}x{height} at offset ({dx}, {dy})"
            );
        }
    }

    fn check_reopen(state: fn(Bounds<gpui::Pixels>) -> gpui::WindowBounds) -> anyhow::Result<()> {
        use gpui::{TitlebarOptions, WindowBounds};

        for titlebar in [None, Some(TitlebarOptions::default())] {
            let next_titlebar = titlebar.as_ref().map(|_| TitlebarOptions::default());
            let (saved, reopened, reported, frame, restored, requested, scale) =
                inspect_window(state, titlebar, async move |cx, hwnd, requested| {
                    if matches!(state(requested), WindowBounds::Windowed(_)) {
                        update_and_wait(cx, |window| window.set_bounds(window.bounds(), None))
                            .await;
                    }
                    let saved = save(cx);
                    restore(hwnd);
                    let frame = visible_frame(hwnd);
                    let (reported, scale) = cx
                        .update(|window, _| (window.bounds(), window.scale_factor()))
                        .unwrap();
                    let hwnd = reopen(cx, saved.0, Some(saved.1), next_titlebar).await;
                    let reopened = save(cx);
                    restore(hwnd);
                    (
                        saved,
                        reopened,
                        reported,
                        frame,
                        visible_frame(hwnd),
                        requested,
                        scale,
                    )
                })?;
            assert_eq!(frame, requested.to_device_pixels(scale));
            assert_eq!(reported.to_device_pixels(scale), frame);
            assert_eq!(saved.0, state(frame.to_pixels(scale)));
            assert_eq!(reopened, saved);
            assert_eq!(restored, frame);
        }
        Ok(())
    }

    fn save(cx: &mut gpui::AsyncWindowContext) -> (gpui::WindowBounds, gpui::DisplayId) {
        cx.update(|window, cx| (window.window_bounds(), window.display(cx).unwrap().id()))
            .unwrap()
    }

    fn observe_bounds<T: 'static>(
        cx: &mut gpui::AsyncWindowContext,
        sample: impl Fn(&gpui::Window) -> T + 'static,
    ) -> gpui::Entity<Vec<T>> {
        use gpui::AppContext;
        cx.update(|window, cx| {
            cx.new(|cx| {
                cx.observe_window_bounds(window, move |events: &mut Vec<T>, window, _| {
                    events.push(sample(window));
                })
                .detach();
                Vec::new()
            })
        })
        .unwrap()
    }

    fn maximize(hwnd: super::HWND) {
        // SAFETY: ShowWindow runs on the test HWND's owner thread outside a GPUI update.
        unsafe {
            let _ = super::ShowWindow(hwnd, super::SW_MAXIMIZE);
        }
    }

    fn restore(hwnd: super::HWND) {
        // SAFETY: Restore the test's live HWND outside the GPUI update without taking focus.
        unsafe {
            let _ = super::ShowWindow(hwnd, super::SW_SHOWNOACTIVATE);
        }
    }

    fn move_maximized(hwnd: super::HWND, display: super::WindowsDisplay) {
        let area = super::get_monitor_info(display.handle)
            .unwrap()
            .monitorInfo
            .rcWork;
        // SAFETY: Move this test's live HWND on its UI thread without activating it.
        unsafe {
            super::SetWindowPos(
                hwnd,
                None,
                area.left,
                area.top,
                area.right - area.left,
                area.bottom - area.top,
                super::SWP_NOACTIVATE | super::SWP_NOZORDER,
            )
            .unwrap();
        }
    }

    async fn reopen(
        cx: &mut gpui::AsyncWindowContext,
        bounds: gpui::WindowBounds,
        display_id: Option<gpui::DisplayId>,
        titlebar: Option<gpui::TitlebarOptions>,
    ) -> super::HWND {
        use gpui::{AppContext, Empty, WindowOptions};
        cx.update(|window, _| window.remove_window()).unwrap();
        cx.foreground_executor().spawn(async {}).await;
        let handle = cx
            .open_window(
                WindowOptions {
                    window_bounds: Some(bounds),
                    display_id,
                    titlebar,
                    show: false,
                    ..Default::default()
                },
                |_, cx| cx.new(|_| Empty),
            )
            .await
            .unwrap();
        let (window, hwnd) = handle
            .update(cx, |_, window, cx| {
                (window.to_async(cx), window_hwnd(window))
            })
            .unwrap();
        *cx = window;
        hwnd
    }

    fn window_hwnd(window: &gpui::Window) -> super::HWND {
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};
        let RawWindowHandle::Win32(raw) = HasWindowHandle::window_handle(window).unwrap().as_raw()
        else {
            unreachable!()
        };
        super::HWND(raw.hwnd.get() as _)
    }

    fn with_custom_title_bar<T: 'static>(
        inspect: impl FnOnce(
            &gpui::Window,
            super::HWND,
            Bounds<DevicePixels>,
            &crate::WindowsPlatform,
        ) -> T
        + 'static,
    ) -> anyhow::Result<T> {
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            gpui::WindowBounds::Windowed,
            None,
            async move |cx, hwnd, requested| {
                cx.update(|window, _| {
                    inspect(
                        window,
                        hwnd,
                        requested.to_device_pixels(window.scale_factor()),
                        &platform,
                    )
                })
                .unwrap()
            },
        )
    }

    #[test]
    fn windowed_restore_placement_respects_the_initial_content_minimum() -> anyhow::Result<()> {
        use gpui::{AppContext, Empty, TitlebarOptions, WindowBounds, WindowOptions};

        let (bounds, viewport, minimum, control_bounds) = inspect_window(
            WindowBounds::Windowed,
            Some(TitlebarOptions::default()),
            async |cx, _, initial| -> anyhow::Result<_> {
                let minimum = size(px(500.), px(120.));
                let control_bounds = cx.update(|window, _| window.bounds())?;
                let window = cx
                    .open_window(
                        WindowOptions {
                            window_bounds: Some(WindowBounds::Windowed(initial)),
                            window_min_size: Some(minimum),
                            focus: false,
                            show: false,
                            ..Default::default()
                        },
                        |_, cx| cx.new(|_| Empty),
                    )
                    .await?;
                window.update(cx, |_, window, _| {
                    let scale = window.scale_factor();
                    (
                        window.bounds().to_device_pixels(scale),
                        window.viewport_size().to_device_pixels(scale),
                        minimum.to_device_pixels(scale),
                        control_bounds.to_device_pixels(scale),
                    )
                })
            },
        )??;

        assert_eq!(
            viewport.width, minimum.width,
            "restored window content width"
        );
        assert_eq!(bounds.origin, control_bounds.origin);
        assert_eq!(bounds.size.height, control_bounds.size.height);
        assert!(viewport.height >= minimum.height);
        Ok(())
    }

    #[test]
    fn set_min_size_updates_and_clears_min_track_size() -> anyhow::Result<()> {
        use gpui::{AppContext, Empty, TitlebarOptions, WindowBounds, WindowOptions};
        use std::rc::Rc;
        use windows::Win32::UI::WindowsAndMessaging::{MINMAXINFO, SendMessageW, WM_GETMINMAXINFO};

        let sentinel = (123, 45);
        let query_min_track = move |hwnd| {
            let mut info = MINMAXINFO {
                ptMinTrackSize: super::POINT {
                    x: sentinel.0,
                    y: sentinel.1,
                },
                ..Default::default()
            };
            // SAFETY: The hidden HWND belongs to this UI thread and `info` outlives the call.
            unsafe {
                SendMessageW(
                    hwnd,
                    WM_GETMINMAXINFO,
                    Some(super::WPARAM(0)),
                    Some(super::LPARAM(&mut info as *mut MINMAXINFO as isize)),
                );
            }
            (info.ptMinTrackSize.x, info.ptMinTrackSize.y)
        };

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            Some(TitlebarOptions::default()),
            async move |cx, hwnd, initial| -> anyhow::Result<()> {
                let inner = platform.window_for_test(hwnd).unwrap();
                let expected = |minimum: gpui::Size<gpui::Pixels>| {
                    let scale = inner.state.scale_factor.get();
                    let minimum = minimum.to_device_pixels(scale);
                    (
                        minimum.width.0 + inner.state.border_offset.width_offset.get(),
                        minimum.height.0 + inner.state.border_offset.height_offset.get(),
                    )
                };

                assert_eq!(query_min_track(hwnd), sentinel);

                let opening = size(px(720.), px(560.));
                cx.update(|window, _| window.set_min_size(Some(opening)))?;
                assert_eq!(query_min_track(hwnd), expected(opening));

                let conference = size(px(380.), px(380.));
                cx.update(|window, _| window.set_min_size(Some(conference)))?;
                assert_eq!(query_min_track(hwnd), expected(conference));

                cx.update(|window, _| window.set_min_size(None))?;
                assert_eq!(query_min_track(hwnd), sentinel);

                let fixed = cx
                    .open_window(
                        WindowOptions {
                            window_bounds: Some(WindowBounds::Windowed(initial)),
                            is_resizable: false,
                            focus: false,
                            show: false,
                            ..Default::default()
                        },
                        |_, cx| cx.new(|_| Empty),
                    )
                    .await?;
                let fixed_hwnd = fixed.update(cx, |_, window, _| window_hwnd(window))?;
                fixed.update(cx, |_, window, _| window.set_min_size(Some(opening)))?;
                assert_eq!(query_min_track(fixed_hwnd), sentinel);
                Ok(())
            },
        )??;
        Ok(())
    }

    fn inspect_window<T: 'static>(
        window_bounds: impl FnOnce(Bounds<gpui::Pixels>) -> gpui::WindowBounds + 'static,
        titlebar: Option<gpui::TitlebarOptions>,
        inspect: impl AsyncFnOnce(&mut gpui::AsyncWindowContext, super::HWND, Bounds<gpui::Pixels>) -> T
        + 'static,
    ) -> anyhow::Result<T> {
        let platform = std::rc::Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(platform, window_bounds, titlebar, inspect)
    }

    #[test]
    fn a_destroying_window_does_not_return_a_uia_provider() -> anyhow::Result<()> {
        use gpui::WindowBounds;
        use std::rc::Rc;
        use windows::Win32::UI::{
            Accessibility::UiaRootObjectId,
            WindowsAndMessaging::{DestroyWindow, SendMessageW, WM_GETOBJECT},
        };

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |_, hwnd, _| {
                let inner = platform.window_for_test(hwnd).unwrap();
                let request_root = move || {
                    // SAFETY: The HWND belongs to this UI thread and the message carries only values.
                    unsafe {
                        SendMessageW(
                            hwnd,
                            WM_GETOBJECT,
                            Some(super::WPARAM(0)),
                            Some(super::LPARAM(UiaRootObjectId as isize)),
                        )
                    }
                    .0
                };
                anyhow::ensure!(
                    request_root() != 0,
                    "the live HWND did not return a provider"
                );

                let close_result = Rc::new(super::Cell::new(None));
                let result = close_result.clone();
                let close = inner.state.callbacks.close.take();
                inner.state.callbacks.close.set(Box::new(move || {
                    result.set(Some(request_root()));
                    if let Some(close) = close {
                        close();
                    }
                }));

                // SAFETY: The test owns the hidden HWND on this thread.
                unsafe { DestroyWindow(hwnd)? };
                anyhow::ensure!(
                    close_result.get() == Some(0),
                    "the HWND returned a provider during WM_DESTROY: {:?}",
                    close_result.get()
                );
                Ok(())
            },
        )?
    }

    pub(super) fn inspect_window_on<T: 'static>(
        platform: std::rc::Rc<crate::WindowsPlatform>,
        window_bounds: impl FnOnce(Bounds<gpui::Pixels>) -> gpui::WindowBounds + 'static,
        titlebar: Option<gpui::TitlebarOptions>,
        inspect: impl AsyncFnOnce(&mut gpui::AsyncWindowContext, super::HWND, Bounds<gpui::Pixels>) -> T
        + 'static,
    ) -> anyhow::Result<T> {
        use gpui::{AppContext, Application, Empty, WindowOptions};
        use std::rc::Rc;
        use windows::Win32::UI::WindowsAndMessaging::PostQuitMessage;

        let _desktop = crate::WindowsPlatform::lock_desktop_for_test();
        let result = Rc::new(Cell::new(None));
        Application::with_platform(platform).run({
            let result = result.clone();
            move |cx| {
                cx.set_quit_mode(gpui::QuitMode::Explicit);
                let initial = window_bounds(Bounds::centered(None, size(px(400.), px(300.)), cx));
                let options = WindowOptions {
                    window_bounds: Some(initial),
                    titlebar,
                    show: false,
                    ..Default::default()
                };
                let window = cx.open_window(options, |_, cx| cx.new(|_| Empty));
                cx.spawn(async move |cx| {
                    let handle = window.await.expect("hidden window did not open");
                    let (mut cx, hwnd) = cx.update(|cx| {
                        handle
                            .update(cx, |_, window, cx| {
                                (window.to_async(cx), window_hwnd(window))
                            })
                            .unwrap()
                    });
                    result.set(Some(inspect(&mut cx, hwnd, initial.get_bounds()).await));
                    // SAFETY: This is the test's own UI thread.
                    unsafe { PostQuitMessage(0) };
                })
                .detach();
            }
        });
        result.take().context("hidden window did not open")
    }

    /// Opens and shows a window, then serves vsync until it stops asking for
    /// frames.
    async fn open_idle_vsync_window(
        cx: &mut gpui::AsyncWindowContext,
        platform: &crate::WindowsPlatform,
        worker: &crate::vsync_worker::VsyncWorker,
    ) -> anyhow::Result<(
        gpui::WindowHandle<gpui::Empty>,
        super::HWND,
        std::sync::Arc<super::registry::VsyncWindows>,
    )> {
        open_idle_vsync_window_with(cx, platform, worker, || gpui::Empty).await
    }

    async fn open_idle_vsync_window_with<V: 'static + gpui::Render>(
        cx: &mut gpui::AsyncWindowContext,
        platform: &crate::WindowsPlatform,
        worker: &crate::vsync_worker::VsyncWorker,
        view: impl FnOnce() -> V + 'static,
    ) -> anyhow::Result<(
        gpui::WindowHandle<V>,
        super::HWND,
        std::sync::Arc<super::registry::VsyncWindows>,
    )> {
        use gpui::{AppContext, WindowOptions};
        use windows::Win32::UI::WindowsAndMessaging::{SW_SHOWNA, ShowWindow};

        // Frame rate limits would defer the frames a test draws back to back.
        let options = WindowOptions {
            show: false,
            inactive_frame_interval: None,
            low_power_frame_interval: None,
            thermal_frame_interval: None,
            ..Default::default()
        };
        let handle = cx.open_window(options, |_, cx| cx.new(|_| view())).await?;
        let hwnd = handle.update(cx, |_, window, _| window_hwnd(window))?;
        let window = platform
            .window_for_test(hwnd)
            .context("window not registered")?;
        let vsync = window
            .resources
            .registry
            .vsync_windows()
            .upgrade()
            .context("vsync registry dropped")?;
        // SAFETY: The test owns this live HWND on the calling thread. Showing it
        // without activation leaves the foreground to other windows.
        unsafe {
            let _ = ShowWindow(hwnd, SW_SHOWNA);
        }
        serve_vsync_until_idle(&vsync, worker, hwnd)?;
        Ok((handle, hwnd, vsync))
    }

    /// Runs `inspect` with a window whose next frame is due as soon as the last
    /// one is drawn, and whose mouse moves again while each move is handled.
    ///
    /// `inspect` gets a function that posts a message to the window, and one that
    /// dispatches messages with a maximum paint delay until it has seen a number
    /// of moves (`m`), wheel steps (`w`) and frames (`f`).
    fn with_due_frames(
        inspect: impl FnOnce(
            &dyn Fn(u32),
            &dyn Fn(usize, std::time::Duration) -> String,
        ) -> anyhow::Result<()>
        + 'static,
    ) -> anyhow::Result<()> {
        use gpui::{DispatchEventResult, PlatformInput, WindowBounds};
        use std::{cell::RefCell, rc::Rc};
        use windows::Win32::{
            Foundation::{LPARAM, WPARAM},
            Graphics::Gdi::InvalidateRect,
            UI::WindowsAndMessaging::{PostMessageW, WHEEL_DELTA, WM_MOUSEMOVE},
        };

        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let worker = platform.install_vsync_for_test();
        inspect_window_on(
            platform.clone(),
            WindowBounds::Windowed,
            None,
            async move |cx, _, _| {
                let (_handle, hwnd, _) = open_idle_vsync_window(cx, &platform, &worker).await?;
                let callbacks = &platform.window_for_test(hwnd).unwrap().state.callbacks;
                let log = Rc::new(RefCell::new(String::new()));
                let next_x = Cell::new(1);
                let post = Rc::new(move |message| {
                    // A move to the last position would not be reported.
                    let x = next_x.replace(next_x.get() + 1);
                    let wheel = WPARAM((WHEEL_DELTA as usize) << 16);
                    // SAFETY: The message targets the live test window and carries only scalars.
                    unsafe { PostMessageW(Some(hwnd), message, wheel, LPARAM(x)) }.unwrap();
                });
                let invalidate = move || {
                    // SAFETY: The test owns this live HWND on the calling thread.
                    unsafe { InvalidateRect(Some(hwnd), None, false) }.unwrap();
                };

                let input = callbacks.input.replace(Some(Box::new({
                    let (log, post) = (log.clone(), post.clone());
                    move |event| {
                        match event {
                            PlatformInput::MouseMove(_) => {
                                log.borrow_mut().push('m');
                                post(WM_MOUSEMOVE);
                            }
                            PlatformInput::Scroll(_) => log.borrow_mut().push('w'),
                            _ => {}
                        }
                        DispatchEventResult {
                            propagate: false,
                            default_prevented: false,
                        }
                    }
                })));
                let request_frame = callbacks.request_frame.replace(Some(Box::new({
                    let log = log.clone();
                    move |_| {
                        log.borrow_mut().push('f');
                        invalidate();
                    }
                })));
                invalidate();
                let result = inspect(&*post, &|length, max_paint_delay| {
                    for _ in 0..100 {
                        if log.borrow().len() >= length {
                            break;
                        }
                        platform.dispatch_next_message_for_test(max_paint_delay);
                    }
                    log.take()
                });
                callbacks.input.replace(input);
                callbacks.request_frame.replace(request_frame);
                result
            },
        )?
    }

    /// Paints and serves vsync until the window stops asking for frames.
    fn serve_vsync_until_idle(
        vsync: &super::registry::VsyncWindows,
        worker: &crate::vsync_worker::VsyncWorker,
        hwnd: super::HWND,
    ) -> anyhow::Result<()> {
        for _ in 0..10 {
            paint(hwnd)?;
            if !request_frames(vsync, worker) {
                anyhow::ensure!(!is_invalidated(hwnd), "an idle window was invalidated");
                return Ok(());
            }
        }
        anyhow::bail!("a drawn window kept requesting vsync")
    }

    /// Runs one vsync scan, as the vsync worker does after each vblank.
    fn request_frames(
        vsync: &super::registry::VsyncWindows,
        worker: &crate::vsync_worker::VsyncWorker,
    ) -> bool {
        vsync.request_frames(worker, None, gpui::FrameRequestSource::LocalSchedule)
    }

    #[test]
    fn window_titles_keep_the_text_after_a_nul() -> anyhow::Result<()> {
        let _desktop = private_desktop()?;
        inspect_window(
            gpui::WindowBounds::Windowed,
            Some(gpui::TitlebarOptions {
                title: Some("Draft\0 1".into()),
                ..Default::default()
            }),
            async move |cx, _, _| {
                cx.update(|window, _| {
                    anyhow::ensure!(window.window_title() == "Draft  1");
                    window.set_window_title("Draft\0 2");
                    anyhow::ensure!(window.window_title() == "Draft  2");
                    Ok(())
                })?
            },
        )?
    }

    /// Delivers `WM_PAINT` now if the window is invalid.
    fn paint(hwnd: super::HWND) -> anyhow::Result<()> {
        // SAFETY: The test owns this live HWND on the calling thread.
        unsafe { windows::Win32::Graphics::Gdi::UpdateWindow(hwnd) }.ok()?;
        Ok(())
    }

    fn is_invalidated(hwnd: super::HWND) -> bool {
        // SAFETY: The test owns this live HWND on the calling thread.
        unsafe { windows::Win32::Graphics::Gdi::GetUpdateRect(hwnd, None, false) }.as_bool()
    }

    async fn update_and_wait(
        cx: &mut gpui::AsyncWindowContext,
        update: impl FnOnce(&mut gpui::Window),
    ) {
        cx.update(|window, _| update(window)).unwrap();
        // Window operations run on the foreground queue after the GPUI update.
        cx.foreground_executor().spawn(async {}).await;
    }

    fn visible_frame(hwnd: super::HWND) -> Bounds<DevicePixels> {
        // Windows 10 only reports the visible frame of a shown window.
        // SAFETY: The test's HWND is live; showing it doesn't activate it.
        unsafe {
            let _ = super::ShowWindow(hwnd, super::SW_SHOWNA);
        }
        let frame = super::visible_frame_rect(hwnd).unwrap();
        Bounds::from_corners(
            point(DevicePixels(frame.left), DevicePixels(frame.top)),
            point(DevicePixels(frame.right), DevicePixels(frame.bottom)),
        )
    }

    fn border(width: i32, height: i32, left: i32, top: i32) -> WindowBorderOffset {
        WindowBorderOffset {
            width_offset: Cell::new(width),
            height_offset: Cell::new(height),
            left_offset: Cell::new(left),
            top_offset: Cell::new(top),
            caption_height: Cell::new(top),
        }
    }
}
