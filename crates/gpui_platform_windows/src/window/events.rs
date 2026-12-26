use std::{cell::RefMut, ops::Range, rc::Rc};

use gpui_util::{ResultExt, collections::FxHashMap};
use windows::{
    Win32::{
        Foundation::*,
        Graphics::Gdi::*,
        System::{
            Ole::{CF_HDROP, RevokeDragDrop},
            SystemServices::*,
        },
        UI::{
            Accessibility::{IRawElementProviderSimple, UiaReturnRawElementProvider},
            Controls::*,
            HiDpi::*,
            Input::{Ime::*, KeyboardAndMouse::*, Pointer::*},
            WindowsAndMessaging::*,
        },
    },
    core::{Owned, PCWSTR, w},
};

use crate::display::{WindowsDisplay, get_monitor_info};
#[cfg(feature = "d3d11")]
use crate::graphics::GraphicsSession;
use crate::keyboard::{
    current_capslock, current_modifiers, is_virtual_key_pressed, parse_normal_key,
};
#[cfg(feature = "d3d11")]
use crate::messages::WM_GPUI_GPU_DEVICE_LOST;
use crate::messages::{
    WM_GPUI_FORCE_UPDATE_WINDOW, WM_GPUI_KEYBOARD_LAYOUT_CHANGED, WM_GPUI_PRESENTABILITY_CHANGED,
    WM_GPUI_SHOW_WINDOW_MENU, WM_GPUI_START_EXTERNAL_DRAG, WM_GPUI_START_WINDOW_DRAG,
};
use crate::system_settings::WheelScrollAmount;
use crate::util::{HiLoWord, get_window_long, logical_point};
use crate::window::{
    CaptionButton, CaptionButtonPress, WindowsWindowInner, WindowsWindowState,
    is_window_presentable, request_foreground, start_external_drag,
};
use gpui::*;

const SIZE_MOVE_LOOP_TIMER_ID: usize = 1;

// Unlike WM_MOUSEMOVE, non-client moves and both leave messages carry no button
// flags. Read the thread's button state in the same order as WM_MOUSEMOVE.
fn current_mouse_button() -> Option<MouseButton> {
    [
        (VK_LBUTTON, MouseButton::Left),
        (VK_RBUTTON, MouseButton::Right),
        (VK_MBUTTON, MouseButton::Middle),
        (
            VK_XBUTTON1,
            MouseButton::Navigate(NavigationDirection::Back),
        ),
        (
            VK_XBUTTON2,
            MouseButton::Navigate(NavigationDirection::Forward),
        ),
    ]
    .into_iter()
    .find_map(|(key, button)| is_virtual_key_pressed(key).then_some(button))
}

fn wheel_modifiers(wparam: WPARAM) -> Modifiers {
    let keys = MODIFIERKEYS_FLAGS(u32::from(wparam.loword()));
    Modifiers {
        shift: keys.contains(MK_SHIFT),
        control: keys.contains(MK_CONTROL),
        ..current_modifiers()
    }
}

pub(super) fn wheel_scroll_delta(
    shift: bool,
    wheel_notches: f32,
    wheel_scroll_amount: WheelScrollAmount,
) -> ScrollDelta {
    let along_axis = |distance| {
        if shift {
            point(distance, 0.0)
        } else {
            point(0.0, distance)
        }
    };
    match wheel_scroll_amount {
        WheelScrollAmount::Page => ScrollDelta::Pages(along_axis(wheel_notches)),
        WheelScrollAmount::Units(units) => {
            ScrollDelta::Lines(along_axis(wheel_notches * units as f32))
        }
    }
}

fn should_suppress_syschar(wparam: WPARAM, is_iconic: bool) -> bool {
    let ch = wparam.0;
    if ch == VK_SPACE.0 as usize {
        return false;
    }
    if ch == VK_RETURN.0 as usize && is_iconic {
        return false;
    }
    true
}

fn should_suppress_syscommand(wparam: WPARAM, lparam: LPARAM, is_movable: bool) -> bool {
    let cmd = (wparam.0 & 0xFFF0) as u32;
    cmd == SC_KEYMENU && lparam.0 != VK_SPACE.0 as isize || cmd == SC_MOVE && !is_movable
}

fn client_modifiers(flags: u16) -> Modifiers {
    let keys = MODIFIERKEYS_FLAGS(u32::from(flags));
    Modifiers {
        shift: keys.contains(MK_SHIFT),
        control: keys.contains(MK_CONTROL),
        ..current_modifiers()
    }
}

impl WindowsWindowInner {
    pub(super) fn handle_msg(
        self: &Rc<Self>,
        handle: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        // Client button messages include Shift and Control. Caption messages
        // carry a hit-test code instead. Restore the outer message on reentry.
        let keys = match msg {
            WM_LBUTTONDOWN | WM_LBUTTONUP | WM_RBUTTONDOWN | WM_RBUTTONUP | WM_MBUTTONDOWN
            | WM_MBUTTONUP | WM_XBUTTONDOWN | WM_XBUTTONUP => Some(wparam.loword()),
            _ => None,
        };
        let previous = self.state.client_button_keys.replace(keys);
        let _restore = gpui_util::defer(|| self.state.client_button_keys.set(previous));
        match msg {
            // `DefWindowProc` answers `MA_NOACTIVATE` for a left click on `HTCAPTION`.
            // The activation is only triggered when `DefWindowProc` handles the following `WM_NCLBUTTONDOWN`.
            // The GPUI event is dispatched in between, so a click handler runs while `active_window` is still
            // whichever window was active before the click. If that handler consumes the
            // press, `DefWindowProc` never sees it, so the window is never activated at all.
            // So, let's eagerly activate the window.
            WM_MOUSEACTIVATE => Some(MA_ACTIVATE as isize),
            WM_ACTIVATE => self.handle_activate_msg(wparam),
            WM_CREATE => self.handle_create_msg(handle),
            WM_MOVE => self.handle_move_msg(handle),
            WM_SIZE => self.handle_size_msg(wparam),
            WM_GETMINMAXINFO => self.handle_get_min_max_info_msg(lparam),
            WM_INITMENU if !self.is_movable => {
                // SAFETY: The receiving window owns this system menu.
                unsafe {
                    let menu = GetSystemMenu(handle, false);
                    if !menu.is_invalid() {
                        let _ = EnableMenuItem(menu, SC_MOVE, MF_BYCOMMAND | MF_GRAYED);
                    }
                }
                None
            }
            WM_ENTERSIZEMOVE | WM_ENTERMENULOOP => self.handle_size_move_loop(handle),
            WM_EXITSIZEMOVE | WM_EXITMENULOOP => self.handle_size_move_loop_exit(handle),
            WM_TIMER => self.handle_timer_msg(handle, wparam),
            WM_NCCALCSIZE => self.handle_calc_client_size(handle, wparam, lparam),
            WM_GETDPISCALEDSIZE => self.handle_get_dpi_scaled_size_msg(handle, wparam, lparam),
            WM_DPICHANGED => self.handle_dpi_changed_msg(handle, wparam, lparam),
            WM_DISPLAYCHANGE => self.handle_display_change_msg(handle),
            WM_NCHITTEST => self.hit_test(
                handle,
                POINT {
                    x: lparam.signed_loword().into(),
                    y: lparam.signed_hiword().into(),
                },
            ),
            WM_THEMECHANGED => self.handle_theme_changed_msg(),
            WM_CAPTURECHANGED => self.handle_capture_changed_msg(handle, lparam),
            WM_PAINT => {
                let result = self.handle_paint_msg(handle);
                self.touch_keyboard_follows_frame();
                result
            }
            WM_CLOSE => self.handle_close_msg(),
            WM_DESTROY => self.handle_destroy_msg(),
            WM_ENABLE if wparam.0 == 0 => {
                self.cancel_touches();
                None
            }
            WM_POINTERCAPTURECHANGED => {
                self.cancel_touch(wparam.loword().into());
                None
            }
            WM_POINTERDOWN | WM_POINTERUPDATE | WM_POINTERUP => {
                self.handle_touch(handle, wparam.loword().into())
            }
            WM_POINTERENTER => {
                self.state.pen_left_at.set(None);
                None
            }
            WM_POINTERLEAVE => {
                self.handle_pen_leave(handle, wparam.loword().into());
                None
            }
            WM_MOUSEMOVE => self.handle_mouse_move_msg(handle, lparam, wparam),
            WM_MOUSELEAVE | WM_NCMOUSELEAVE => {
                self.handle_mouse_leave_msg(handle, current_mouse_button())
            }
            WM_NCMOUSEMOVE => self.handle_nc_mouse_move_msg(handle, lparam),
            // Treat double click as a second single click, since we track the double clicks ourselves.
            // If you don't interact with any elements, this will fall through to the windows default
            // behavior of toggling whether the window is maximized.
            WM_NCLBUTTONDBLCLK | WM_NCLBUTTONDOWN => {
                self.handle_nc_mouse_down_msg(handle, MouseButton::Left, wparam, lparam)
            }
            WM_NCRBUTTONDBLCLK | WM_NCRBUTTONDOWN => {
                self.handle_nc_mouse_down_msg(handle, MouseButton::Right, wparam, lparam)
            }
            WM_NCMBUTTONDBLCLK | WM_NCMBUTTONDOWN => {
                self.handle_nc_mouse_down_msg(handle, MouseButton::Middle, wparam, lparam)
            }
            WM_NCXBUTTONDBLCLK | WM_NCXBUTTONDOWN => {
                self.handle_xbutton_msg(handle, wparam, lparam, |this, handle, button, lparam| {
                    this.handle_nc_mouse_down_msg(handle, button, wparam, lparam)
                })
            }
            WM_NCLBUTTONUP => {
                self.handle_nc_mouse_up_msg(handle, MouseButton::Left, wparam, lparam)
            }
            WM_NCRBUTTONUP => {
                self.handle_nc_mouse_up_msg(handle, MouseButton::Right, wparam, lparam)
            }
            WM_NCMBUTTONUP => {
                self.handle_nc_mouse_up_msg(handle, MouseButton::Middle, wparam, lparam)
            }
            WM_NCXBUTTONUP => {
                self.handle_xbutton_msg(handle, wparam, lparam, |this, handle, button, lparam| {
                    this.handle_nc_mouse_up_msg(handle, button, wparam, lparam)
                })
            }
            WM_LBUTTONDOWN => self.handle_mouse_down_msg(handle, MouseButton::Left, lparam),
            WM_RBUTTONDOWN => self.handle_mouse_down_msg(handle, MouseButton::Right, lparam),
            WM_MBUTTONDOWN => self.handle_mouse_down_msg(handle, MouseButton::Middle, lparam),
            WM_XBUTTONDOWN => {
                self.handle_xbutton_msg(handle, wparam, lparam, Self::handle_mouse_down_msg)
            }
            WM_LBUTTONUP => self.handle_mouse_up_msg(handle, MouseButton::Left, wparam, lparam),
            WM_RBUTTONUP => self.handle_mouse_up_msg(handle, MouseButton::Right, wparam, lparam),
            WM_MBUTTONUP => self.handle_mouse_up_msg(handle, MouseButton::Middle, wparam, lparam),
            WM_XBUTTONUP => {
                self.handle_xbutton_msg(handle, wparam, lparam, |this, handle, button, lparam| {
                    this.handle_mouse_up_msg(handle, button, wparam, lparam)
                })
            }
            WM_MOUSEWHEEL => self.handle_mouse_wheel_msg(handle, wparam, lparam),
            WM_MOUSEHWHEEL => self.handle_mouse_horizontal_wheel_msg(handle, wparam, lparam),
            WM_UNICHAR => Some(self.handle_unichar_msg(wparam, lparam)),
            WM_SYSKEYUP => self.handle_syskeyup_msg(wparam, lparam),
            WM_KEYDOWN | WM_SYSKEYDOWN => {
                self.handle_dispatched_keydown_msg(handle, wparam, lparam)
            }
            WM_KEYUP => self.handle_keyup_msg(wparam, lparam),
            WM_CHAR => self.handle_char_msg(wparam, lparam),
            WM_SYSCHAR => self.handle_syschar_msg(handle, wparam),
            WM_SYSCOMMAND => {
                should_suppress_syscommand(wparam, lparam, self.is_movable).then_some(0)
            }
            WM_PASTE => self.handle_paste_msg(),
            WM_IME_STARTCOMPOSITION => {
                self.state.last_ime_caret.set(None);
                self.handle_ime_position(handle)
            }
            WM_IME_COMPOSITION => self.handle_ime_composition(handle, lparam),
            WM_IME_ENDCOMPOSITION => self.handle_ime_end_composition(),
            WM_IME_REQUEST => self.handle_ime_request(handle, wparam, lparam),
            WM_SETCURSOR => self.handle_set_cursor(lparam),
            WM_SETTINGCHANGE => self.handle_system_settings_changed(handle, wparam, lparam),
            WM_INPUTLANGCHANGE => self.handle_input_language_changed(),
            WM_SHOWWINDOW => self.handle_window_visibility_changed(handle, wparam),
            DM_POINTERHITTEST => self.handle_dm_pointer_hit_test(wparam),
            WM_GETOBJECT => self.handle_wm_getobject(wparam, lparam),
            WM_GPUI_PRESENTABILITY_CHANGED => self.handle_presentability_changed(wparam),
            WM_GPUI_FORCE_UPDATE_WINDOW
            | WM_GPUI_SHOW_WINDOW_MENU
            | WM_GPUI_START_WINDOW_DRAG
            | WM_GPUI_START_EXTERNAL_DRAG => self.handle_gpui_events(handle, msg, wparam, lparam),
            #[cfg(feature = "d3d11")]
            WM_GPUI_GPU_DEVICE_LOST => self.handle_gpui_events(handle, msg, wparam, lparam),
            _ => None,
        }
    }

    fn handle_move_msg(self: &Rc<Self>, handle: HWND) -> Option<isize> {
        self.state.sync_geometry();
        // WM_MOVE can precede WM_SIZE, so the previous client size can't locate the new window.
        self.update_display(handle)?;
        self.state.notify_moved();
        Some(0)
    }

    fn update_display(self: &Rc<Self>, handle: HWND) -> Option<()> {
        // SAFETY: This is the live HWND receiving the message.
        let monitor = unsafe { MonitorFromWindow(handle, MONITOR_DEFAULTTONULL) };
        if !monitor.is_invalid() && self.state.display.get().handle != monitor {
            self.set_display(WindowsDisplay::new(
                WindowsDisplay::display_id_for_monitor(monitor),
            )?);
            // A move to a monitor with the same scale sends no `WM_DPICHANGED`.
            self.refit_fullscreen_window();
        }
        Some(())
    }

    fn handle_get_min_max_info_msg(&self, lparam: LPARAM) -> Option<isize> {
        if !self.is_resizable {
            return None;
        }
        let min_size = self.state.min_size.get()?;
        let scale_factor = self.state.scale_factor.get();
        let boarder_offset = &self.state.border_offset;

        unsafe {
            let minmax_info = &mut *(lparam.0 as *mut MINMAXINFO);
            // Rounded like the size a window is created and resized with.
            let min_size = min_size.to_device_pixels(scale_factor);
            minmax_info.ptMinTrackSize.x = min_size.width.0 + boarder_offset.width_offset.get();
            minmax_info.ptMinTrackSize.y = min_size.height.0 + boarder_offset.height_offset.get();
        }
        Some(0)
    }

    fn handle_size_msg(self: &Rc<Self>, wparam: WPARAM) -> Option<isize> {
        // Minimizing and restoring both arrive as `WM_SIZE`; the deferred report
        // reads `IsIconic` at delivery, so one call covers both directions.
        self.report_visibility();
        self.keep_buffers_while(wparam.0 != SIZE_MINIMIZED as usize);

        if wparam.0 == SIZE_MINIMIZED as usize {
            if let Some(request_frame) = self.state.callbacks.request_frame.take() {
                self.state.restore_from_minimized.set(Some(request_frame));
            }
            return Some(0);
        }

        if let Some(request_frame) = self.state.restore_from_minimized.take() {
            self.state.callbacks.request_frame.set(request_frame);
            // The display may have changed while the window was minimized.
            self.refit_fullscreen_window();
        }

        // A resize that keeps the top left corner sends no `WM_MOVE`.
        self.update_display(self.hwnd);
        self.handle_size_change();
        Some(0)
    }

    fn handle_size_change(&self) {
        // Present the next frame after a resize, restore or DPI change, whatever its scene is.
        self.state.renderer.borrow_mut().forget_presented_frame();
        let Some(device_size) = self.state.sync_geometry() else {
            return;
        };
        self.state.renderer.borrow_mut().resize(device_size);
        self.state.callbacks.resize.with(|callback| {
            callback(self.state.content_size(), self.state.scale_factor.get());
        });
    }

    fn keep_buffers_while(self: &Rc<Self>, shown: bool) {
        // Another SIZE_MINIMIZED does not mean the window used its buffers again.
        if !shown && self.state.buffer_release.borrow().is_hidden() {
            return;
        }
        let weak_window = Rc::downgrade(self);
        let executor = &self.resources.executor;
        let background = executor.background_executor();
        let release = async move {
            while let Some(window) = weak_window.upgrade() {
                // SAFETY: This window owns its HWND until it handles WM_DESTROY.
                if window.destroyed.get() || !unsafe { IsIconic(window.hwnd) }.as_bool() {
                    return;
                }
                if let Some(_draw) = window.resources.draw_coordinator.try_begin_draw()
                    && let Ok(mut renderer) = window.state.renderer.try_borrow_mut()
                {
                    renderer.release_window_buffers().log_err();
                    return;
                }
                // Let a draw on the shared D3D11 context finish first.
                drop(window);
                background.timer(std::time::Duration::from_secs(1)).await;
            }
        };
        let mut buffers = self.state.buffer_release.borrow_mut();
        buffers.keep_while(shown, executor, release);
    }

    fn handle_size_move_loop(&self, handle: HWND) -> Option<isize> {
        unsafe {
            let ret = SetTimer(
                Some(handle),
                SIZE_MOVE_LOOP_TIMER_ID,
                USER_TIMER_MINIMUM,
                None,
            );
            if ret == 0 {
                log::error!(
                    "unable to create timer: {}",
                    std::io::Error::last_os_error()
                );
            }
        }
        None
    }

    fn handle_size_move_loop_exit(&self, handle: HWND) -> Option<isize> {
        unsafe {
            KillTimer(Some(handle), SIZE_MOVE_LOOP_TIMER_ID).log_err();
        }
        None
    }

    fn handle_timer_msg(&self, handle: HWND, wparam: WPARAM) -> Option<isize> {
        if wparam.0 == SIZE_MOVE_LOOP_TIMER_ID {
            if let Some(platform) = self.resources.platform.upgrade() {
                platform.drain_during_resize();
            }
            self.handle_paint_msg(handle)
        } else {
            None
        }
    }

    fn handle_paint_msg(&self, handle: HWND) -> Option<isize> {
        self.draw_window(handle, false)
    }

    fn handle_close_msg(&self) -> Option<isize> {
        let callbacks = &self.state.callbacks;
        if callbacks.should_close.with(|callback| callback()) == Some(false) {
            return Some(0);
        }

        // DefWindowProcW would destroy the HWND before GPUI processes the close.
        // Leave native destruction to WindowsWindow::drop.
        if let Some(callback) = callbacks.close.take() {
            callback();
        }
        Some(0)
    }

    fn handle_destroy_msg(&self) -> Option<isize> {
        self.destroyed.set(true);
        if self.state.a11y.provider_returned.replace(false) {
            // SAFETY: WM_DESTROY runs while the HWND is valid. A null provider
            // tells UI Automation to release its raised-event map for this HWND.
            unsafe {
                UiaReturnRawElementProvider(
                    self.hwnd,
                    WPARAM(0),
                    LPARAM(0),
                    None::<&IRawElementProviderSimple>,
                );
            }
        }
        self.unregister();
        // SAFETY: WM_DESTROY runs while the HWND is still valid, including when
        // Windows destroys owned windows without going through WindowsWindow::drop.
        unsafe { RevokeDragDrop(self.hwnd) }.log_err();
        let callback = { self.state.callbacks.close.take() };
        if let Some(owner) = self.modal_owner {
            let registry = &self.resources.registry;
            let target = if registry.has_modal_dialog(owner) {
                // A dialog that another one blocks leaves the focus where it is.
                registry
                    .activation_target(registry.get(owner))
                    .filter(|window| window.can_activate())
                    .map(|window| window.hwnd)
            } else {
                // SAFETY: The dialog is being destroyed before its native owner.
                unsafe {
                    let _ = EnableWindow(owner, true);
                }
                Some(owner)
            };
            if let Some(target) = target {
                request_foreground(target);
            }
        }

        if let Some(callback) = callback {
            callback();
        }
        Some(0)
    }

    fn button_modifiers(&self) -> Modifiers {
        self.state
            .client_button_keys
            .get()
            .map_or_else(current_modifiers, client_modifiers)
    }

    fn handle_mouse_move_msg(&self, handle: HWND, lparam: LPARAM, wparam: WPARAM) -> Option<isize> {
        let x = lparam.signed_loword() as f32;
        let y = lparam.signed_hiword() as f32;
        let scale_factor = self.state.scale_factor.get();
        let new_position = logical_point(x, y, scale_factor);
        // Windows repeats the last position of a pen that is gone.
        if self.state.pen_left_at.get() == Some(new_position) {
            return Some(1);
        }
        self.state.pen_left_at.set(None);

        let was_hovered = self.state.hovered.get();
        self.start_tracking_mouse(handle, TME_LEAVE);

        let pressed_button = match MODIFIERKEYS_FLAGS(wparam.loword() as u32) {
            flags if flags.contains(MK_LBUTTON) => Some(MouseButton::Left),
            flags if flags.contains(MK_RBUTTON) => Some(MouseButton::Right),
            flags if flags.contains(MK_MBUTTON) => Some(MouseButton::Middle),
            flags if flags.contains(MK_XBUTTON1) => {
                Some(MouseButton::Navigate(NavigationDirection::Back))
            }
            flags if flags.contains(MK_XBUTTON2) => {
                Some(MouseButton::Navigate(NavigationDirection::Forward))
            }
            _ => None,
        };

        // Suppress synthetic WM_MOUSEMOVE events that Windows fires when a window
        // repaints under the cursor (e.g. command palette opening). These are not
        // real mouse movements and should not move the editor cursor or clobber
        // selections. After a leave, the first move can return to the same position.
        if was_hovered
            && pressed_button.is_none()
            && new_position == self.state.mouse_position.get()
        {
            return Some(1);
        }
        self.restore_cursor_after_hide();
        self.state.mouse_position.set(new_position);

        let input = PlatformInput::MouseMove(MouseMoveEvent {
            position: new_position,
            pressed_button,
            modifiers: client_modifiers(wparam.loword()),
        });
        let handled = self.state.callbacks.dispatch_input(input);
        if handled { Some(0) } else { Some(1) }
    }

    fn handle_mouse_leave_msg(
        &self,
        handle: HWND,
        pressed_button: Option<MouseButton>,
    ) -> Option<isize> {
        self.state.mouse_tracking.set(None);
        // WM_MOUSELEAVE is sent when the mouse moves between the client and non-client area.
        // GPUI handles input in both, so it shouldn't count as leaving the window.
        let mut cursor = POINT::default();
        if unsafe { GetCursorPos(&mut cursor) }.is_ok()
            && unsafe { WindowFromPoint(cursor) } == handle
        {
            return Some(0);
        }
        self.finish_mouse_exit(pressed_button);
        Some(0)
    }

    /// Windows turns the moves of a pen into mouse messages, but it doesn't report that the mouse
    /// left when the pen goes out of reach.
    fn handle_pen_leave(&self, handle: HWND, id: u32) {
        let mut info = POINTER_INFO::default();
        // SAFETY: The current pointer message supplies the ID and the output lives through the call.
        if unsafe { GetPointerInfo(id, &mut info) }.is_err()
            || info.pointerType != PT_PEN
            || info.pointerFlags.contains(POINTER_FLAG_INRANGE)
        {
            return;
        }
        let mut position = info.ptPixelLocation;
        // SAFETY: The message belongs to the live HWND and the point is writable.
        if unsafe { ScreenToClient(handle, &mut position) }.as_bool() {
            self.state.pen_left_at.set(Some(logical_point(
                position.x as f32,
                position.y as f32,
                self.state.scale_factor.get(),
            )));
        }
        self.finish_mouse_exit(None);
    }

    fn finish_mouse_exit(&self, pressed_button: Option<MouseButton>) {
        // Crossing the frame can queue both client and non-client leaves.
        if self.state.mouse_exit_sent.replace(true) {
            return;
        }
        self.state.hovered.set(false);
        // The next window's `WM_SETCURSOR` picks its own cursor, so we just clear
        // the flag for tight `is_cursor_visible()` semantics.
        if let Some(platform) = self.resources.platform.upgrade() {
            platform.restore_cursor_visibility();
        }
        // Closing a window hides its HWND, which can report that the mouse left
        // before the queued destruction runs. GPUI has already removed the window.
        if !self.is_registered() {
            return;
        }
        let callbacks = &self.state.callbacks;
        callbacks
            .hover_status_change
            .with(|callback| callback(false));
        callbacks.dispatch_input(PlatformInput::MouseExited(MouseExitEvent {
            position: self.state.mouse_position.get(),
            pressed_button,
            modifiers: current_modifiers(),
        }));
    }

    fn handle_syskeyup_msg(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        let virtual_key = VIRTUAL_KEY(wparam.loword());
        let suppress_system_menu = matches!(virtual_key, VK_MENU | VK_LMENU | VK_RMENU | VK_F10);

        let Some(input) = handle_key_event(wparam, lparam, &self.state, false, |keystroke, _| {
            PlatformInput::KeyUp(KeyUpEvent { keystroke })
        }) else {
            return suppress_system_menu.then_some(0);
        };
        let input_callback = &self.state.callbacks.input;
        if input_callback.with(|callback| callback(input)).is_none() {
            return suppress_system_menu.then_some(0);
        }

        // Always return 0 to indicate that the message was handled, so we could properly handle `ModifiersChanged` event.
        Some(0)
    }

    /// Offers a key to the app before the message loop translates and dispatches it.
    pub(crate) fn offer_key(&self, wparam: WPARAM, lparam: LPARAM) -> bool {
        let handled = self.handle_keydown_msg(wparam, lparam) == Some(0);
        self.state.key_was_offered.set(!handled);
        handled
    }

    /// Another message loop on this thread, such as the run loop of Foundation,
    /// translates and dispatches a key without offering it first.
    fn handle_dispatched_keydown_msg(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if self.state.key_was_offered.take() || self.handle_keydown_msg(wparam, lparam) != Some(0) {
            return None;
        }
        // The app has used the key, so the characters that it was translated to must not be typed.
        let mut msg = MSG::default();
        for (first, last) in [(WM_CHAR, WM_DEADCHAR), (WM_SYSCHAR, WM_SYSDEADCHAR)] {
            // SAFETY: PeekMessageW writes a message from this UI thread's queue.
            while unsafe { PeekMessageW(&mut msg, Some(handle), first, last, PM_REMOVE) }.as_bool()
            {
                if msg.message == WM_QUIT {
                    // SAFETY: This only sets the quit flag of the calling thread again.
                    unsafe { PostQuitMessage(msg.wParam.0 as i32) };
                    return Some(0);
                }
            }
        }
        Some(0)
    }

    // It's a known bug that you can't trigger `ctrl-shift-0`. See:
    // https://superuser.com/questions/1455762/ctrl-shift-number-key-combination-has-stopped-working-for-a-few-numbers
    pub(crate) fn handle_keydown_msg(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        // The accent is typed before the key arrives, so Backspace deletes it and Enter sends it.
        let vkey = VIRTUAL_KEY(wparam.loword());
        if let Some(accent) = crate::keyboard::finish_dead_key(vkey, lparam) {
            self.with_input_handler(|input_handler| {
                input_handler.replace_text_in_range(None, &accent);
            });
        }

        let Some(input) = handle_key_event(
            wparam,
            lparam,
            &self.state,
            true,
            |keystroke, prefer_character_input| {
                PlatformInput::KeyDown(KeyDownEvent {
                    keystroke,
                    is_held: lparam.0 & (0x1 << 30) > 0,
                    prefer_character_input,
                })
            },
        ) else {
            return Some(1);
        };
        let types_character = matches!(
            &input,
            PlatformInput::KeyDown(KeyDownEvent { keystroke, .. })
                if keystroke.key_char.is_some()
                    && !keystroke.modifiers.platform
                    && keystroke.modifiers.control == keystroke.modifiers.alt
        );

        if !self.state.callbacks.dispatch_input(input) {
            return Some(1);
        }
        if types_character {
            crate::keyboard::end_dead_key(vkey, lparam);
        }
        Some(0)
    }

    fn handle_keyup_msg(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        let Some(input) = handle_key_event(wparam, lparam, &self.state, false, |keystroke, _| {
            PlatformInput::KeyUp(KeyUpEvent { keystroke })
        }) else {
            return Some(1);
        };

        let handled = self.state.callbacks.dispatch_input(input);
        if handled { Some(0) } else { Some(1) }
    }

    fn handle_char_msg(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        let mut input = self.parse_char_message(wparam)?;
        // Repeat the decoded character, keeping UTF-16 surrogate pairs together.
        let repeats = usize::from(lparam.loword());
        if repeats > 1 {
            input = input.repeat(repeats);
        }
        self.with_input_handler(|input_handler| {
            input_handler.replace_text_in_range(None, &input);
        });

        Some(0)
    }

    fn handle_unichar_msg(&self, wparam: WPARAM, lparam: LPARAM) -> isize {
        // Input tools probe for support before sending a UTF-32 code point.
        if wparam.0 == UNICODE_NOCHAR as usize {
            return 1;
        }
        self.state.pending_surrogate.set(None);
        if let Ok(value) = u32::try_from(wparam.0)
            && let Some(ch) = char::from_u32(value)
            && !ch.is_control()
        {
            let text = ch
                .encode_utf8(&mut [0; 4])
                .repeat(usize::from(lparam.loword()).max(1));
            self.with_input_handler(|handler| handler.replace_text_in_range(None, &text));
        }
        0
    }

    fn handle_syschar_msg(&self, handle: HWND, wparam: WPARAM) -> Option<isize> {
        // SAFETY: `handle` is this window, live while its own message is dispatched; `IsIconic`
        // only reads its state.
        let is_iconic = unsafe { IsIconic(handle).as_bool() };
        should_suppress_syschar(wparam, is_iconic).then_some(0)
    }

    fn handle_paste_msg(self: &Rc<Self>) -> Option<isize> {
        let focus_id = self.with_input_handler(|handler| handler.focus_id())??;
        let own_owner = self.resources.platform_window_handle;
        let platform = self.resources.platform.upgrade()?;
        let item = platform.read_from_clipboard(own_owner)?;

        // WM_PASTE can be sent while App is mutably borrowed, so defer both the query and the edit
        // and check that the original field still has focus before pasting.
        let this = Rc::downgrade(self);
        self.resources
            .executor
            .spawn(async move {
                let Some(this) = this.upgrade() else { return };
                this.with_input_handler(|handler| {
                    if handler.focus_id() == Some(focus_id)
                        && handler.query_accepts_focused_text_input()
                    {
                        handler.paste(item);
                    }
                });
            })
            .detach();
        Some(0)
    }

    fn handle_mouse_down_msg(
        &self,
        handle: HWND,
        button: MouseButton,
        lparam: LPARAM,
    ) -> Option<isize> {
        self.clear_pending_capture_cancel();
        // SAFETY: The receiving HWND belongs to this UI thread.
        unsafe { SetCapture(handle) };
        self.end_composition_on_press(handle);

        let handled = self.state.callbacks.input.with(|callback| {
            let x = lparam.signed_loword();
            let y = lparam.signed_hiword();
            let physical_point = point(DevicePixels(x as i32), DevicePixels(y as i32));
            let click_count = self.count_click(handle, button, physical_point);
            let scale_factor = self.state.scale_factor.get();

            let input = PlatformInput::MouseDown(MouseDownEvent {
                button,
                position: logical_point(x as f32, y as f32, scale_factor),
                modifiers: self.button_modifiers(),
                click_count,
                first_mouse: false,
            });
            !callback(input).propagate
        });

        if handled == Some(true) {
            Some(0)
        } else {
            Some(1)
        }
    }

    /// Counts the press of the message being handled, before a listener gets it and can transfer
    /// the capture. Without the capture, the release may go to another window.
    fn count_click(
        &self,
        handle: HWND,
        button: MouseButton,
        position: Point<DevicePixels>,
    ) -> usize {
        // SAFETY: GetMessageTime only reads the state of the calling thread.
        let time = unsafe { GetMessageTime() } as u32;
        let count = self.state.click_state.update(button, position, time);
        // SAFETY: GetCapture queries this UI thread's capture.
        if unsafe { GetCapture() } != handle {
            self.held_buttons().release(button);
        }
        count
    }

    fn held_buttons(&self) -> RefMut<'_, HeldButtons> {
        RefMut::map(self.state.click_state.clicks.borrow_mut(), |clicks| {
            &mut clicks.held
        })
    }

    fn handle_mouse_up_msg(
        &self,
        handle: HWND,
        button: MouseButton,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        const BUTTONS: MODIFIERKEYS_FLAGS = MODIFIERKEYS_FLAGS(
            MK_LBUTTON.0 | MK_RBUTTON.0 | MK_MBUTTON.0 | MK_XBUTTON1.0 | MK_XBUTTON2.0,
        );
        let button_held = (MODIFIERKEYS_FLAGS(wparam.loword() as u32) & BUTTONS).0 != 0;
        if !button_held && self.state.pending_capture_cancel.borrow().is_none() {
            self.held_buttons().clear();
        }

        // Client presses take the capture too; keep it while another button is
        // down, or a drag would stop at the window's edge and miss its release,
        // and while a caption press still owns it.
        if !button_held && !self.state.caption_button_press.get().is_held() {
            // SAFETY: Release the client press's capture on the receiving UI thread.
            unsafe {
                // A late release can arrive after another window took capture.
                if GetCapture() == handle {
                    ReleaseCapture().log_err();
                }
            }
        }

        let position = POINT {
            x: lparam.signed_loword().into(),
            y: lparam.signed_hiword().into(),
        };
        self.mouse_up(handle, button, position, None)
    }

    /// Ends a mouse press, completing a held caption button when the release
    /// lands on it and the app did not handle the release itself.
    ///
    /// `position` is in client coordinates and `nc_hit` is the non-client hit
    /// test for a release that arrived as `WM_NC*BUTTONUP`.
    fn mouse_up(
        &self,
        handle: HWND,
        button: MouseButton,
        position: POINT,
        nc_hit: Option<u32>,
    ) -> Option<isize> {
        let mut held_buttons = self.held_buttons();
        held_buttons.release(button);
        if held_buttons.pressed_button().is_none() {
            self.state.pending_capture_cancel.take();
        }
        drop(held_buttons);
        let press = if button == MouseButton::Left {
            self.state.caption_button_press.take()
        } else {
            CaptionButtonPress::Idle
        };

        let logical_position = logical_point(
            position.x as f32,
            position.y as f32,
            self.state.scale_factor.get(),
        );
        let result = self.dispatch_mouse_up(button, logical_position);
        if !press.is_held() {
            return if result.is_some_and(|result| !result.propagate) {
                Some(0)
            } else {
                nc_hit.is_none().then_some(1)
            };
        }

        // SAFETY: The input callback may have transferred capture to another window.
        if unsafe { GetCapture() } != handle {
            return Some(0);
        }
        // SAFETY: This window owns capture and the press has already been taken.
        unsafe { ReleaseCapture().log_err() };

        let CaptionButtonPress::Held(pressed) = press else {
            return Some(0);
        };
        if !result.is_some_and(|result| result.propagate) || self.destroyed.get() {
            return Some(0);
        }
        // MouseUp updates GPUI's hitboxes before we resolve the native resize border.
        let released_on = nc_hit.or_else(|| {
            let mut screen = position;
            // SAFETY: The message's HWND is live and screen is writable.
            if !unsafe { ClientToScreen(handle, &mut screen) }.as_bool() {
                return None;
            }
            self.hit_test(handle, screen).map(|hit| hit as u32)
        });
        if released_on.and_then(CaptionButton::from_hit) == Some(pressed) {
            self.finish_caption_button_press(handle, pressed);
        }
        Some(0)
    }

    fn dispatch_mouse_up(
        &self,
        button: MouseButton,
        position: Point<Pixels>,
    ) -> Option<DispatchEventResult> {
        let click_count = self.state.click_state.clicks.borrow_mut().release(button);
        self.state.callbacks.input.with(|callback| {
            callback(PlatformInput::MouseUp(MouseUpEvent {
                button,
                position,
                // Caption releases and synthetic cancellations have no client key flags.
                modifiers: self.button_modifiers(),
                click_count,
            }))
        })
    }

    fn handle_xbutton_msg(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
        handler: impl Fn(&Self, HWND, MouseButton, LPARAM) -> Option<isize>,
    ) -> Option<isize> {
        let nav_dir = match wparam.hiword() {
            XBUTTON1 => NavigationDirection::Back,
            XBUTTON2 => NavigationDirection::Forward,
            _ => return Some(1),
        };
        // Unlike the other mouse buttons, WM_XBUTTONDOWN and WM_XBUTTONUP
        // require TRUE when the window processes the message.
        handler(self, handle, MouseButton::Navigate(nav_dir), lparam).map(|_| 1)
    }

    fn handle_mouse_wheel_msg(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        let modifiers = wheel_modifiers(wparam);

        let scale_factor = self.state.scale_factor.get();
        let settings = &self.system_settings().mouse_wheel_settings;
        let wheel_scroll_amount = if modifiers.shift {
            settings.wheel_scroll_chars.get()
        } else {
            settings.wheel_scroll_lines.get()
        };
        let wheel_notches = wparam.signed_hiword() as f32 / WHEEL_DELTA as f32;
        let delta = wheel_scroll_delta(modifiers.shift, wheel_notches, wheel_scroll_amount);
        let mut cursor_point = POINT {
            x: lparam.signed_loword().into(),
            y: lparam.signed_hiword().into(),
        };
        unsafe { ScreenToClient(handle, &mut cursor_point).ok().log_err() };
        let input = PlatformInput::Scroll(ScrollEvent {
            position: logical_point(cursor_point.x as f32, cursor_point.y as f32, scale_factor),
            delta,
            modifiers,
            touch_phase: TouchPhase::Moved,
            source: ScrollSource::Pointer,
        });
        let handled = self.state.callbacks.dispatch_input(input);
        if handled { Some(0) } else { Some(1) }
    }

    fn handle_mouse_horizontal_wheel_msg(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        let scale_factor = self.state.scale_factor.get();
        let wheel_scroll_chars = self
            .system_settings()
            .mouse_wheel_settings
            .wheel_scroll_chars
            .get();

        let wheel_notches = -f32::from(wparam.signed_hiword()) / WHEEL_DELTA as f32;
        let delta = wheel_scroll_delta(true, wheel_notches, wheel_scroll_chars);
        let mut cursor_point = POINT {
            x: lparam.signed_loword().into(),
            y: lparam.signed_hiword().into(),
        };
        unsafe { ScreenToClient(handle, &mut cursor_point).ok().log_err() };
        let event = PlatformInput::Scroll(ScrollEvent {
            position: logical_point(cursor_point.x as f32, cursor_point.y as f32, scale_factor),
            delta,
            modifiers: wheel_modifiers(wparam),
            touch_phase: TouchPhase::Moved,
            source: ScrollSource::Pointer,
        });
        let handled = self.state.callbacks.dispatch_input(event);
        if handled { Some(0) } else { Some(1) }
    }

    pub(super) fn retrieve_caret_rect(&self) -> Option<RECT> {
        self.with_input_handler_and_scale_factor(|input_handler, scale_factor| {
            let bounds = input_handler.ime_candidate_bounds()?;
            Some(ime_caret_rect(bounds, scale_factor))
        })
    }

    fn handle_ime_position(&self, handle: HWND) -> Option<isize> {
        if let Some(caret) = self.retrieve_caret_rect() {
            self.update_ime_position(handle, caret);
        }
        Some(0)
    }

    pub(super) fn update_ime_position(&self, handle: HWND, caret: RECT) {
        if self.state.last_ime_caret.get() == Some(caret) {
            return;
        }
        let Some(ctx) = ImeContext::get(handle) else {
            return;
        };
        let origin = POINT {
            x: caret.left,
            y: caret.top,
        };
        unsafe {
            ImmSetCompositionWindow(
                *ctx,
                &COMPOSITIONFORM {
                    dwStyle: CFS_POINT,
                    ptCurrentPos: origin,
                    ..Default::default()
                },
            )
            .ok()
            .log_err();

            if ImmSetCandidateWindow(
                *ctx,
                &CANDIDATEFORM {
                    dwStyle: CFS_EXCLUDE,
                    ptCurrentPos: origin,
                    rcArea: caret,
                    ..Default::default()
                },
            )
            .ok()
            .log_err()
            .is_some()
            {
                self.state.last_ime_caret.set(Some(caret));
                log::trace!(
                    "native caret {} {} {} {}",
                    caret.left,
                    caret.top,
                    caret.right,
                    caret.bottom
                );
            }
        }
    }

    fn update_ime_enabled(&self, handle: HWND) {
        if self.state.callbacks.input_handler.is_running() {
            return;
        }
        let Some((focus, ime_enabled, marked)) =
            (match self.with_input_handler(|input_handler| input_handler.try_query_ime_state()) {
                Some(Some(state)) => Some(state),
                Some(None) => None,
                None => Some((None, false, false)),
            })
        else {
            return;
        };
        let refocused = self.state.ime_focus.replace(focus) != focus;
        if refocused {
            self.state.last_ime_caret.set(None);
        }
        if refocused || !marked {
            self.cancel_ime_composition(handle);
        }
        if ime_enabled == self.state.ime_enabled.get() {
            return;
        }
        self.state.last_ime_caret.set(None);
        self.state.ime_enabled.set(ime_enabled);
        unsafe {
            if ime_enabled {
                ImmAssociateContextEx(handle, HIMC::default(), IACE_DEFAULT)
                    .ok()
                    .log_err();
            } else {
                // The IME context is per-thread, so without this check a change in this
                // window's text input state could commit an IME composition happening in another window.
                if GetFocus() == handle {
                    finish_ime_composition(handle, CPS_COMPLETE);
                }
                ImmAssociateContextEx(handle, HIMC::default(), 0)
                    .ok()
                    .log_err();
            }
        }
    }

    /// A press leaves the text of a composition in its field.
    pub(super) fn end_composition_on_press(&self, handle: HWND) {
        if self.state.ime_composing.get() {
            self.cancel_ime_composition(handle);
            self.with_input_handler(|input_handler| input_handler.unmark_text());
        }
    }

    /// Drops the native composition after the application ended it or moved the
    /// focus, so its text cannot reach the next field.
    pub(super) fn cancel_ime_composition(&self, handle: HWND) {
        if self.state.ime_composing.replace(false) {
            self.state.ime_cancelling.set(true);
            finish_ime_composition(handle, CPS_CANCEL);
            self.state.ime_cancelling.set(false);
        }
    }

    fn handle_ime_composition(&self, handle: HWND, lparam: LPARAM) -> Option<isize> {
        if self.state.ime_cancelling.get() {
            return Some(0);
        }
        let ctx = ImeContext::get(handle)?;
        self.handle_ime_composition_inner(
            lparam,
            |kind| parse_ime_composition_string(*ctx, kind),
            || {
                let attributes = read_ime_composition(*ctx, GCS_COMPATTR).unwrap_or_default();
                (attributes, retrieve_composition_cursor_position(*ctx))
            },
        )
    }

    fn handle_ime_request(&self, handle: HWND, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        match wparam.0 as u32 {
            IMR_QUERYCHARPOSITION => Some(self.handle_imr_query_char_position(handle, lparam)),
            IMR_DOCUMENTFEED => {
                Some(self.handle_imr_reconvert(lparam, ImeTextRequest::DocumentFeed))
            }
            IMR_RECONVERTSTRING => {
                Some(self.handle_imr_reconvert(lparam, ImeTextRequest::Reconvert))
            }
            IMR_CONFIRMRECONVERTSTRING => Some(self.handle_imr_confirm_reconvert(lparam)),
            _ => None,
        }
    }

    fn handle_imr_query_char_position(&self, handle: HWND, lparam: LPARAM) -> isize {
        if lparam.0 == 0 {
            return 0;
        }
        let dest = lparam.0 as *mut IMECHARPOSITION;
        // SAFETY: For `IMR_QUERYCHARPOSITION`, Win32 guarantees `lparam` points to a writable
        // `IMECHARPOSITION` whose `dwSize` describes the caller's struct size. We use an unaligned
        // read in case a caller passes an arbitrarily aligned buffer.
        let mut char_pos = unsafe { dest.read_unaligned() };
        if (char_pos.dwSize as usize) < std::mem::size_of::<IMECHARPOSITION>() {
            return 0;
        }
        let requested_offset = char_pos.dwCharPos as usize;
        let Some(caret) =
            self.with_input_handler_and_scale_factor(|input_handler, scale_factor| {
                let bounds = if let Some(marked) = input_handler.marked_text_range() {
                    let pos = marked
                        .start
                        .saturating_add(requested_offset)
                        .min(marked.end);
                    if pos < marked.end {
                        input_handler
                            .bounds_for_range(pos..pos.saturating_add(1))
                            .or_else(|| input_handler.bounds_for_range(pos..pos))
                    } else {
                        input_handler.bounds_for_range(pos..pos)
                    }
                    .or_else(|| input_handler.ime_candidate_bounds())
                } else {
                    input_handler.ime_candidate_bounds()
                }?;
                Some(ime_caret_rect(bounds, scale_factor))
            })
        else {
            return 0;
        };

        let mut client_rect = RECT::default();
        // SAFETY: `handle` is this live HWND receiving `WM_IME_REQUEST`.
        if unsafe { GetClientRect(handle, &mut client_rect) }.is_err() {
            return 0;
        }
        let mut client_origin = POINT::default();
        // SAFETY: `handle` is this live HWND and `client_origin` is valid writable memory.
        if !unsafe { ClientToScreen(handle, &mut client_origin) }.as_bool() {
            return 0;
        }
        let Some((pt, line_height, document_rect)) =
            ime_char_position_from_rects(caret, client_rect, client_origin)
        else {
            return 0;
        };
        char_pos.pt = pt;
        char_pos.cLineHeight = line_height;
        char_pos.rcDocument = document_rect;
        // SAFETY: We verified `dwSize >= size_of::<IMECHARPOSITION>()` above.
        unsafe { dest.write_unaligned(char_pos) };
        1
    }

    fn handle_imr_reconvert(&self, lparam: LPARAM, request: ImeTextRequest) -> isize {
        let Some(ImeText { header, utf16, .. }) = self
            .with_input_handler(|input_handler| ImeText::read(input_handler, request))
            .flatten()
        else {
            return 0;
        };

        let required_bytes = header.dwSize as usize;
        if lparam.0 == 0 {
            return required_bytes as isize;
        }
        let dest = lparam.0 as *mut u8;
        // SAFETY: For non-null `lparam`, Win32 specifies it points to a `RECONVERTSTRING` buffer
        // whose `dwSize` holds the buffer capacity in bytes.
        let caller_size =
            unsafe { dest.cast::<RECONVERTSTRING>().read_unaligned() }.dwSize as usize;
        if caller_size < required_bytes {
            return 0;
        }
        // SAFETY: `caller_size >= required_bytes`, and `required_bytes` equals
        // `size_of::<RECONVERTSTRING>() + (utf16.len() + 1) * size_of::<u16>()`.
        unsafe {
            dest.cast::<RECONVERTSTRING>().write_unaligned(header);
            let str_dest = dest.add(header.dwStrOffset as usize);
            std::ptr::copy_nonoverlapping(
                utf16.as_ptr().cast::<u8>(),
                str_dest,
                utf16.len() * std::mem::size_of::<u16>(),
            );
            str_dest
                .add(utf16.len() * std::mem::size_of::<u16>())
                .cast::<u16>()
                .write_unaligned(0);
        }
        required_bytes as isize
    }

    fn handle_imr_confirm_reconvert(&self, lparam: LPARAM) -> isize {
        if lparam.0 == 0 {
            return 0;
        }
        // SAFETY: For `IMR_CONFIRMRECONVERTSTRING`, Win32 supplies a readable `RECONVERTSTRING`.
        let header = unsafe { (lparam.0 as *const RECONVERTSTRING).read_unaligned() };
        let accepted = self.with_input_handler(|input_handler| {
            if !input_handler.query_accepts_text_input() {
                return None;
            }
            let text = ImeText::read(input_handler, ImeTextRequest::Reconvert)?;
            let confirmed = confirmed_reconvert_range(&header, text.utf16.len())?;
            let range = text.start + confirmed.start..text.start + confirmed.end;
            if range == text.composition {
                return Some(());
            }
            // The composition that follows replaces the marked text or the selection, so the
            // field has to select what the input method chose.
            if input_handler.marked_text_range().is_some() {
                return None;
            }
            input_handler.set_selected_text_range(range.clone());
            if input_handler.selected_text_range(true)?.range == range {
                return Some(());
            }
            input_handler.set_selected_text_range(text.composition);
            None
        });
        isize::from(accepted.flatten().is_some())
    }

    /// A composition that is cancelled with `CPS_CANCEL` only reports its end,
    /// so the text it leaves marked is removed here.
    fn handle_ime_end_composition(&self) -> Option<isize> {
        if !self.state.ime_cancelling.get() && self.state.ime_composing.replace(false) {
            self.remove_marked_text();
        }
        None
    }

    fn remove_marked_text(&self) -> Option<()> {
        // An IME can cancel after the field ended composition and selected
        // other text. An empty replacement with no range would delete it.
        self.with_input_handler(|input_handler| {
            if let Some(marked) = input_handler.marked_text_range() {
                input_handler.replace_text_in_range(Some(marked), "");
            }
        })
    }

    pub(super) fn handle_ime_composition_inner(
        &self,
        lparam: LPARAM,
        read_string: impl Fn(IME_COMPOSITION_STRING) -> Option<Vec<u16>>,
        read_attributes_and_cursor: impl FnOnce() -> (Vec<u8>, usize),
    ) -> Option<isize> {
        let lparam = lparam.0 as u32;
        if lparam == 0 {
            self.state.ime_composing.set(false);
            self.remove_marked_text()?;
            Some(0)
        } else {
            if lparam & GCS_RESULTSTR.0 > 0 {
                self.state.ime_composing.set(false);
                let comp_result = read_string(GCS_RESULTSTR)?;
                self.with_input_handler(|input_handler| {
                    input_handler
                        .replace_text_in_range(None, &String::from_utf16_lossy(&comp_result));
                })?;
            }
            if lparam & GCS_COMPSTR.0 > 0 {
                let comp_string = read_string(GCS_COMPSTR)?;
                self.state.ime_composing.set(!comp_string.is_empty());
                let selection =
                    (!comp_string.is_empty() && lparam & GCS_CURSORPOS.0 > 0).then(|| {
                        let (attributes, cursor) = read_attributes_and_cursor();
                        composition_selection(&attributes, cursor, comp_string.len())
                    });
                self.with_input_handler(|input_handler| {
                    if !comp_string.is_empty() || input_handler.marked_text_range().is_some() {
                        input_handler.replace_and_mark_text_in_range(
                            None,
                            &String::from_utf16_lossy(&comp_string),
                            selection,
                        );
                    }
                })?;
                if self.state.ime_composing.get() {
                    self.handle_ime_position(self.hwnd);
                }
            }
            if lparam & (GCS_RESULTSTR.0 | GCS_COMPSTR.0) > 0 {
                return Some(0);
            }

            // currently, we don't care other stuff
            None
        }
    }

    fn handle_calc_client_size(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if !self.hide_title_bar || self.state.is_fullscreen() {
            return None;
        }

        unsafe {
            let rect = if wparam.0 == 0 {
                lparam.0 as *mut RECT
            } else {
                &raw mut (*(lparam.0 as *mut NCCALCSIZE_PARAMS)).rgrc[0]
            };
            let saved = *rect;
            let result = DefWindowProcW(handle, WM_NCCALCSIZE, wparam, lparam);
            // Maximized windows overhang the monitor by the full frame on every side.
            let top = if self.state.is_maximized() {
                (*rect).left - saved.left
            } else {
                self.state.border_offset.top_offset.get()
            };
            (*rect).top = saved.top + top;
            Some(result.0 as isize)
        }
    }

    fn handle_activate_msg(self: &Rc<Self>, wparam: WPARAM) -> Option<isize> {
        self.state.last_ime_caret.set(None);
        let activated = wparam.loword() > 0;
        if !activated {
            self.state.pressed_key_names.borrow_mut().clear();
        }

        let this = self.clone();

        if !activated {
            self.state.pending_surrogate.set(None);
            if let Some(platform) = self.resources.platform.upgrade() {
                platform.restore_cursor_visibility();
            }
        }

        // When the window is activated (gains focus), reset the modifier tracking state.
        // This fixes the issue where Alt-Tab away and back leaves stale modifier state
        // (especially the Alt key) because Windows doesn't always send key-up events to
        // windows that have lost focus.
        if activated {
            if this.resources.registry.uncover(this.hwnd) {
                this.wake_vsync_if_shown();
            }
            this.state.last_reported_modifiers.set(None);
            this.state.last_reported_capslock.set(None);

            let input = PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                modifiers: current_modifiers(),
                capslock: current_capslock(),
            });
            this.state.callbacks.dispatch_input(input);
        }

        self.resources
            .executor
            .spawn(async move {
                if !this.is_registered() {
                    return;
                }
                this.state.a11y.update_window_focus(activated);
                let callbacks = &this.state.callbacks;
                if this.is_registered() {
                    callbacks
                        .active_status_change
                        .with(|callback| callback(activated));
                }
                // The releases of held keys go to the window that has the focus now.
                if !activated
                    && this.is_registered()
                    && !this.is_active()
                    && current_modifiers() != Modifiers::default()
                {
                    let input = PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                        modifiers: Modifiers::default(),
                        capslock: current_capslock(),
                    });
                    callbacks.dispatch_input(input);
                }
            })
            .detach();

        None
    }

    fn handle_wm_getobject(&self, wparam: WPARAM, lparam: LPARAM) -> Option<isize> {
        if self.destroyed.get() {
            return hidden_titlebar_getobject_result(self.hide_title_bar, lparam);
        }
        // When the window draws its own titlebar, Windows still keeps
        // `WS_SYSMENU` / `WS_MINIMIZEBOX` / `WS_MAXIMIZEBOX` so Snap Layouts,
        // the system menu, and window animations keep working, and collapses
        // the non-client top inset via `WM_NCCALCSIZE`. Returning `0` (or
        // falling through to `DefWindowProcW`) for `OBJID_TITLEBAR` makes UIA
        // instantiate the default non-client TitleBar proxy with offscreen
        // Minimize/Maximize/Close buttons alongside the app's own caption
        // buttons. Return `E_NOINTERFACE` so UIA omits the hidden native
        // titlebar while leaving client-area AccessKit nodes untouched.
        if let Some(result) = hidden_titlebar_getobject_result(self.hide_title_bar, lparam) {
            return Some(result);
        }
        // Calls made while the adapter is in use can pump messages, and the text
        // services framework asks for the focused object while a window activates.
        // Let `DefWindowProcW` answer those requests instead of borrowing again.
        if self.state.a11y.is_busy() {
            return None;
        }
        let result = self.state.a11y.with_adapter(|a11y| {
            a11y.adapter.handle_wm_getobject(
                accesskit_windows::WPARAM(wparam.0),
                accesskit_windows::LPARAM(lparam.0),
                &mut a11y.activation_handler,
            )
        })?;
        // Release the adapter before calling `.into()`, because
        // it calls `UiaReturnRawElementProvider` which may send a nested
        // `WM_GETOBJECT` back into this window procedure.
        self.state.a11y.provider_returned.set(true);
        let lresult: accesskit_windows::LRESULT = result.into();
        Some(lresult.0)
    }

    fn handle_create_msg(&self, handle: HWND) -> Option<isize> {
        if self.hide_title_bar {
            notify_frame_changed(handle);
            Some(0)
        } else {
            None
        }
    }

    /// Windows sends this before `WM_DPICHANGED`. By default it scales the window
    /// together with its borders, but those don't grow in proportion, so the
    /// content would change its logical size.
    fn handle_get_dpi_scaled_size_msg(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        // SAFETY: This is the live HWND receiving the message.
        let minimized = unsafe { IsIconic(handle) }.as_bool();
        if minimized || self.state.is_fullscreen() || self.state.is_maximized() {
            return None;
        }
        let new_dpi = wparam.0 as u32;
        let borders = &self.state.border_offset;
        let new_borders = borders.clone();
        new_borders
            .update(handle, new_dpi, self.hide_title_bar)
            .log_err()?;
        if self.hide_title_bar {
            // The top border is as thick as DWM draws it, which is only known once the window has
            // its new scale. `WM_DPICHANGED` makes up for the difference.
            new_borders.set_top(borders.top_offset.get());
        }
        // SAFETY: Windows supplies a SIZE that is writable for the duration of this message.
        let window = unsafe { &mut *(lparam.0 as *mut SIZE) };
        let content = size(
            DevicePixels(window.cx - borders.width_offset.get()),
            DevicePixels(window.cy - borders.height_offset.get()),
        )
        .to_pixels(self.state.scale_factor.get())
        .to_device_pixels(new_dpi as f32 / USER_DEFAULT_SCREEN_DPI as f32);
        window.cx = content.width.0 + new_borders.width_offset.get();
        window.cy = content.height.0 + new_borders.height_offset.get();
        Some(1)
    }

    fn handle_dpi_changed_msg(
        self: &Rc<Self>,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        self.state.window_theme.take();
        let new_dpi = wparam.loword() as f32;

        let is_maximized = self.state.is_maximized();
        let new_scale_factor = new_dpi / USER_DEFAULT_SCREEN_DPI as f32;
        self.state.scale_factor.set(new_scale_factor);
        let previous_top = self.state.border_offset.top_offset.get();
        self.state
            .border_offset
            .update(handle, new_dpi as u32, self.hide_title_bar)
            .log_err();

        self.state
            .direct_manipulation
            .set_scale_factor(new_scale_factor);

        if self.state.is_fullscreen() {
            // The suggested rect would scale the window past the monitor it has to cover.
            // SAFETY: This is the live HWND receiving WM_DPICHANGED.
            let monitor = unsafe { MonitorFromWindow(handle, MONITOR_DEFAULTTONEAREST) };
            get_monitor_info(monitor)
                .and_then(|info| {
                    self.state
                        .place_rect(info.monitorInfo.rcMonitor, SWP_FRAMECHANGED)
                })
                .log_err();
        } else if is_maximized {
            // SAFETY: This is the live HWND receiving WM_DPICHANGED.
            let monitor = unsafe { MonitorFromWindow(handle, MONITOR_DEFAULTTONEAREST) };
            self.state.place_maximized(monitor).log_err();
        } else if let Some(frame) = self.state.pending_dpi_change_frame.take() {
            self.state
                .place_rect(self.state.window_rect_for_frame(frame), SWP_FRAMECHANGED)
                .log_err();
        } else {
            // SAFETY: WM_DPICHANGED supplies a RECT valid for the duration of this message.
            let mut rect = unsafe { *(lparam.0 as *const RECT) };
            if self.hide_title_bar {
                rect.bottom += self.state.border_offset.top_offset.get() - previous_top;
            }
            self.state
                .place_rect(rect, SET_WINDOW_POS_FLAGS::default())
                .log_err();
        }

        // `WM_SIZE` and `WM_MOVE` only arrive if the client area's device-pixel
        // size or origin changed, but both logical values change with the scale
        // either way.
        self.handle_size_change();
        self.reconcile_display(handle);
        self.state.last_ime_caret.set(None);
        if self.state.ime_composing.get() || self.state.ime_enabled.get() {
            self.handle_ime_position(handle);
        }

        Some(0)
    }

    pub(super) fn reconcile_display(self: &Rc<Self>, handle: HWND) {
        if self.destroyed.get() {
            return;
        }
        // SAFETY: `handle` is this window's live HWND on the UI thread.
        let monitor = unsafe { MonitorFromWindow(handle, MONITOR_DEFAULTTONULL) };
        if monitor.is_invalid() {
            return;
        }
        let Some(new_display) =
            WindowsDisplay::new(WindowsDisplay::display_id_for_monitor(monitor))
        else {
            return;
        };
        let current = self.state.display.get();
        if current.handle != monitor {
            self.set_display(new_display);
        } else if current.scale_factor() != new_display.scale_factor() {
            self.state.display.set(new_display);
        }
    }

    // Windows keeps a fullscreen window's size when the display under it changes resolution.
    fn refit_fullscreen_window(self: &Rc<Self>) {
        let this = self.clone();
        self.resources
            .executor
            .spawn(async move {
                // SAFETY: The window is not destroyed, so its HWND is live on this thread.
                if this.destroyed.get()
                    || !this.state.is_fullscreen()
                    || unsafe { IsIconic(this.hwnd) }.as_bool()
                {
                    return;
                }
                // SAFETY: As above.
                let monitor = unsafe { MonitorFromWindow(this.hwnd, MONITOR_DEFAULTTONEAREST) };
                get_monitor_info(monitor)
                    .and_then(|info| {
                        this.state
                            .place_rect(info.monitorInfo.rcMonitor, SWP_FRAMECHANGED)
                    })
                    .log_err();
            })
            .detach();
    }

    fn handle_display_change_msg(self: &Rc<Self>, handle: HWND) -> Option<isize> {
        self.refit_fullscreen_window();
        let new_monitor = unsafe { MonitorFromWindow(handle, MONITOR_DEFAULTTONULL) };
        if new_monitor.is_invalid() {
            log::error!("No monitor detected!");
            return None;
        }
        let new_display = WindowsDisplay::new(WindowsDisplay::display_id_for_monitor(new_monitor))?;
        self.set_display(new_display);
        Some(0)
    }

    // Windows can deliver `WM_DISPLAYCHANGE` and `WM_MOVE` while GPUI is
    // updating a window (e.g. a clipboard read during a draw pumps sent
    // messages), so report the change after that update completes.
    fn set_display(self: &Rc<Self>, display: WindowsDisplay) {
        self.state.display.set(display);
        self.resources
            .registry
            .set_refresh_interval(self.hwnd, display.refresh_interval());
        if let Some(platform) = self.resources.platform.upgrade() {
            platform.mark_vsync_refresh();
        }
        let this = self.clone();
        self.resources
            .executor
            .spawn(async move {
                let callbacks = &this.state.callbacks;
                callbacks.display_changed.with(|callback| callback());
            })
            .detach();
    }

    fn point_in_input_region(&self, handle: HWND, screen: POINT) -> bool {
        let region = self.state.input_region.borrow();
        if !region.is_restricted() {
            return true;
        }
        if region.is_empty() {
            return false;
        }
        let mut client = screen;
        // SAFETY: `handle` is this thread's live window and `client` is valid stack storage.
        if !unsafe { ScreenToClient(handle, &mut client) }.as_bool() {
            return true;
        }
        region.contains_device_point(
            point(DevicePixels(client.x), DevicePixels(client.y)),
            self.state.scale_factor.get(),
        )
    }

    fn hit_test(&self, handle: HWND, screen: POINT) -> Option<isize> {
        // Closing a window unregisters it before its queued HWND destruction runs.
        // Calling the GPUI hit-test callback after that logs "window not found".
        if !self.is_registered() {
            return None;
        }
        if !self.point_in_input_region(handle, screen) {
            return Some(HTTRANSPARENT as isize);
        }
        if self.state.is_fullscreen() {
            return None;
        }

        let mut client = screen;
        // SAFETY: The message is for this live HWND and client is writable.
        unsafe { ScreenToClient(handle, &mut client) }.ok().ok()?;
        let position = logical_point(
            client.x as f32,
            client.y as f32,
            self.state.scale_factor.get(),
        );
        let hit_test = &self.state.callbacks.hit_test_window_control;
        let drag_area = match hit_test.with(|callback| callback(position)).flatten() {
            Some(WindowControlArea::Close) => Some(HTCLOSE as isize),
            Some(WindowControlArea::Max) if self.is_resizable => Some(HTMAXBUTTON as isize),
            Some(WindowControlArea::Min) if self.is_minimizable => Some(HTMINBUTTON as isize),
            Some(WindowControlArea::Drag | WindowControlArea::Max | WindowControlArea::Min)
                if self.is_movable =>
            {
                Some(HTCAPTION as isize)
            }
            Some(WindowControlArea::Max | WindowControlArea::Min) => Some(HTNOWHERE as isize),
            Some(WindowControlArea::Drag) | None => None,
        };

        if !self.hide_title_bar {
            // If the OS draws the title bar, we don't need to handle hit test messages.
            return drag_area;
        }

        // A popup has no sizing frame, even if its options make it resizable.
        let style = WINDOW_STYLE(get_window_long(self.hwnd, GWL_STYLE) as _);
        if !style.contains(WS_THICKFRAME) || self.state.is_maximized() {
            return drag_area;
        }

        // With a custom title bar, ask the system theme where the resize border is
        // over the top of the window, so it matches windows with a system title bar.
        let edge = self.hit_test_caption_resize(handle, screen);
        let is_button = drag_area.is_some_and(|hit| CaptionButton::from_hit(hit as u32).is_some());
        match edge {
            Some(HTTOP | HTTOPLEFT | HTTOPRIGHT) => edge.map(|hit| hit as _),
            Some(HTLEFT | HTRIGHT) if !is_button => edge.map(|hit| hit as _),
            _ => drag_area,
        }
    }

    fn handle_theme_changed_msg(&self) -> Option<isize> {
        self.state.window_theme.take();
        None
    }

    fn hit_test_caption_resize(&self, handle: HWND, screen: POINT) -> Option<u32> {
        let mut window = RECT::default();
        unsafe { GetWindowRect(handle, &mut window) }.log_err()?;
        let width = window.right - window.left;
        let point = POINT {
            x: screen.x - window.left,
            y: screen.y - window.top,
        };
        let mut theme = self.state.window_theme.borrow_mut();
        let theme = theme.get_or_insert_with(|| unsafe {
            Owned::new(OpenThemeDataForDpi(
                Some(handle),
                w!("WINDOW"),
                GetDpiForWindow(handle),
            ))
        });
        if !theme.is_invalid() {
            let caption = RECT {
                left: 0,
                top: 0,
                right: width,
                bottom: self.state.border_offset.caption_height(),
            };
            let hit = unsafe {
                HitTestThemeBackground(
                    **theme,
                    None,
                    WP_CAPTIONSIZINGTEMPLATE.0,
                    FS_ACTIVE.0,
                    HIT_TEST_BACKGROUND_OPTIONS(
                        HTTB_SIZINGTEMPLATE.0
                            | HTTB_RESIZINGBORDER_LEFT.0
                            | HTTB_RESIZINGBORDER_TOP.0
                            | HTTB_RESIZINGBORDER_RIGHT.0,
                    ),
                    &caption,
                    None,
                    point,
                )
            };
            if let Ok(hit) = hit {
                return Some(hit.into());
            }
        }
        // Without a theme, the top edge is as thick as the side frames, and
        // its corners are where it meets them.
        let (frame, _, _, _) = self.state.border_offset.sides();
        if !(0..frame).contains(&point.y) {
            return None;
        }
        Some(if point.x < frame {
            HTTOPLEFT
        } else if point.x >= width - frame {
            HTTOPRIGHT
        } else {
            HTTOP
        })
    }

    fn handle_nc_mouse_move_msg(&self, handle: HWND, lparam: LPARAM) -> Option<isize> {
        let was_hovered = self.state.hovered.get();
        self.start_tracking_mouse(handle, TME_LEAVE | TME_NONCLIENT);

        let scale_factor = self.state.scale_factor.get();

        let mut cursor_point = POINT {
            x: lparam.signed_loword().into(),
            y: lparam.signed_hiword().into(),
        };
        unsafe { ScreenToClient(handle, &mut cursor_point).ok().log_err() };
        let position = logical_point(cursor_point.x as f32, cursor_point.y as f32, scale_factor);
        let pressed_button = current_mouse_button();
        if pressed_button.is_none()
            && !self.state.nc_button_pressed.take()
            && was_hovered
            && position == self.state.mouse_position.get()
        {
            return None;
        }
        self.restore_cursor_after_hide();
        self.state.mouse_position.set(position);

        let input = PlatformInput::MouseMove(MouseMoveEvent {
            position,
            pressed_button,
            modifiers: current_modifiers(),
        });
        let handled = self.state.callbacks.dispatch_input(input);
        if handled { Some(0) } else { None }
    }

    /// Runs the action for a caption button whose press was released on it.
    fn finish_caption_button_press(&self, handle: HWND, pressed: CaptionButton) {
        // A listener can close the window during the `MouseUp` dispatch, and
        // posting the action to a destroyed window would go nowhere.
        if self.destroyed.get() {
            return;
        }

        match pressed {
            CaptionButton::Minimize if self.is_minimizable => {
                // SAFETY: The receiving window is still live and the command takes no pointers.
                unsafe { ShowWindowAsync(handle, SW_MINIMIZE).ok().log_err() };
            }
            CaptionButton::Maximize if self.is_resizable => {
                self.toggle_maximize();
            }
            CaptionButton::Close => {
                // SAFETY: WM_CLOSE carries no borrowed data to the receiving window.
                unsafe {
                    PostMessageW(Some(handle), WM_CLOSE, WPARAM::default(), LPARAM::default())
                        .log_err()
                };
            }
            CaptionButton::Minimize | CaptionButton::Maximize => {}
        }
    }

    fn clear_pending_capture_cancel(&self) {
        if self.state.pending_capture_cancel.take().is_some() {
            self.held_buttons().clear();
        }
    }

    /// Cancels a press when capture is transferred or released without a mouse-up.
    fn handle_capture_changed_msg(self: &Rc<Self>, handle: HWND, lparam: LPARAM) -> Option<isize> {
        // `WM_CAPTURECHANGED` reports the window gaining the capture in
        // `lParam`; `wParam` is unused.
        let new_capture = HWND(lparam.0 as _);
        if new_capture == handle {
            return None;
        }
        let mut held_buttons = self.held_buttons();
        if self.state.caption_button_press.take().is_held() {
            held_buttons.press(MouseButton::Left);
        }
        if held_buttons.pressed_button().is_none() {
            return None;
        }
        drop(held_buttons);

        // This runs in the window procedure, so the update waits for the
        // executor. A listener may still own the input callback at this point.
        let window = Rc::downgrade(self);
        let cancel = self.resources.executor.spawn(async move {
            let Some(window) = window.upgrade() else {
                return;
            };
            window.state.pending_capture_cancel.take();
            let modifiers = window.button_modifiers();
            let mouse_ups = window
                .state
                .click_state
                .clicks
                .borrow_mut()
                .cancel(modifiers);
            for mouse_up in mouse_ups {
                window.state.callbacks.input.with(|input| input(mouse_up));
            }
            window.handle_mouse_leave_msg(handle, None);
        });
        self.state.pending_capture_cancel.replace(Some(cancel));
        None
    }

    fn handle_nc_mouse_down_msg(
        &self,
        handle: HWND,
        button: MouseButton,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        self.clear_pending_capture_cancel();
        self.state.nc_button_pressed.set(true);
        // Only app-drawn caption buttons are ours to end. With the OS title bar
        // `DefWindowProc` owns the press, its capture and the action.
        let captured = if button == MouseButton::Left
            && self.hide_title_bar
            && let Some(control) = CaptionButton::from_hit(wparam.0 as u32)
        {
            // `DefWindowProc` captures the mouse for the caption press we take
            // from it. Without the capture, the moves and the release go to
            // whatever window is under the pointer once it leaves this one.
            // SAFETY: The receiving HWND belongs to this UI thread.
            unsafe { SetCapture(handle) };
            // Another window owns the mouse, so leave the press to
            // `DefWindowProc` instead of holding one that no release can end.
            // SAFETY: GetCapture queries this UI thread's capture.
            if unsafe { GetCapture() } == handle {
                self.state
                    .caption_button_press
                    .set(CaptionButtonPress::Held(control));
                true
            } else {
                false
            }
        } else {
            false
        };

        let handled = self.state.callbacks.input.with(|callback| {
            let scale_factor = self.state.scale_factor.get();
            let mut cursor_point = POINT {
                x: lparam.signed_loword().into(),
                y: lparam.signed_hiword().into(),
            };
            // SAFETY: The receiving HWND is live and cursor_point is writable.
            unsafe { ScreenToClient(handle, &mut cursor_point).ok().log_err() };
            let physical_point = point(DevicePixels(cursor_point.x), DevicePixels(cursor_point.y));
            let click_count = self.count_click(handle, button, physical_point);

            let input = PlatformInput::MouseDown(MouseDownEvent {
                button,
                position: logical_point(cursor_point.x as f32, cursor_point.y as f32, scale_factor),
                modifiers: current_modifiers(),
                click_count,
                first_mouse: false,
            });
            !callback(input).propagate
        });

        if handled == Some(true) {
            // The app took the press, so only the capture stays ours: it
            // still returns the release to this window, but the platform
            // does not act on it.
            if captured && self.state.caption_button_press.get().is_held() {
                self.state
                    .caption_button_press
                    .set(CaptionButtonPress::AppHandled);
            }
            if !captured && button == MouseButton::Left && self.hide_title_bar {
                // `DefWindowProc` never sees this press. Capture the mouse as for a
                // client press, or a drag from the title bar loses its moves and
                // release once the pointer leaves the window.
                // SAFETY: The receiving HWND belongs to this UI thread.
                unsafe { SetCapture(handle) };
                // SAFETY: GetCapture queries this UI thread's capture.
                if unsafe { GetCapture() } == handle {
                    self.held_buttons().press(button);
                }
            }
            return Some(0);
        }

        captured.then_some(0)
    }

    fn handle_nc_mouse_up_msg(
        &self,
        handle: HWND,
        button: MouseButton,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        let mut position = POINT {
            x: lparam.signed_loword().into(),
            y: lparam.signed_hiword().into(),
        };
        // SAFETY: The receiving HWND is live and position is writable.
        unsafe { ScreenToClient(handle, &mut position).ok().log_err() };
        if button == MouseButton::Right && self.hide_title_bar && wparam.0 == HTCAPTION as usize {
            let position = logical_point(
                position.x as f32,
                position.y as f32,
                self.state.scale_factor.get(),
            );
            if self
                .dispatch_mouse_up(button, position)
                .is_none_or(|result| result.propagate && !result.default_prevented)
            {
                self.request_window_menu(lparam);
            }
            return Some(0);
        }
        self.mouse_up(handle, button, position, Some(wparam.0 as u32))
    }

    fn handle_set_cursor(&self, lparam: LPARAM) -> Option<isize> {
        let resizing = matches!(
            lparam.loword() as u32,
            HTLEFT
                | HTRIGHT
                | HTTOP
                | HTTOPLEFT
                | HTTOPRIGHT
                | HTBOTTOM
                | HTBOTTOMLEFT
                | HTBOTTOMRIGHT
        );
        self.state.resizing_cursor.set(resizing);
        self.apply_cursor(self.resources.platform.upgrade()?.cursor_handle())
            .then_some(1)
    }

    fn handle_system_settings_changed(
        &self,
        handle: HWND,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if wparam.0 != 0 {
            self.state.click_state.system_update(wparam.0);
            self.state
                .border_offset
                .update(
                    handle,
                    unsafe { GetDpiForWindow(handle) },
                    self.hide_title_bar,
                )
                .log_err();
            // system settings may emit a window message which wants to take the refcell self.state, so drop it

            self.system_settings().update(wparam.0);
        } else {
            self.handle_system_theme_changed(lparam)?;
        };

        Some(0)
    }

    fn handle_system_theme_changed(&self, lparam: LPARAM) -> Option<isize> {
        // lParam is a pointer to a string that indicates the area containing the system parameter
        // that was changed.
        let parameter = PCWSTR::from_raw(lparam.0 as _);
        if unsafe { !parameter.is_null() && !parameter.is_empty() }
            && let Some(parameter_string) = unsafe { parameter.to_string() }.log_err()
        {
            log::info!("System settings changed: {}", parameter_string);
            if parameter_string.as_str() == "ImmersiveColorSet" {
                self.apply_appearance(self.resources.platform.upgrade()?.window_appearance());
            }
        }
        Some(0)
    }

    fn handle_input_language_changed(&self) -> Option<isize> {
        unsafe {
            PostMessageW(
                Some(self.resources.platform_window_handle),
                WM_GPUI_KEYBOARD_LAYOUT_CHANGED,
                WPARAM(self.resources.validation_number),
                LPARAM(0),
            )
            .log_err();
        }
        Some(0)
    }

    fn handle_window_visibility_changed(
        self: &Rc<Self>,
        handle: HWND,
        wparam: WPARAM,
    ) -> Option<isize> {
        self.report_visibility();
        if wparam.0 == 1 {
            self.state.renderer.borrow_mut().forget_presented_frame();
            self.draw_window(handle, false);
        }
        None
    }

    /// The vsync thread saw the window become presentable or stop being so.
    /// Cloaking, e.g. switching virtual desktops, sends the window no message
    /// of its own.
    fn handle_presentability_changed(self: &Rc<Self>, wparam: WPARAM) -> Option<isize> {
        if wparam.0 != self.resources.validation_number {
            return None;
        }
        self.state.renderer.borrow_mut().forget_presented_frame();
        self.report_visibility();
        Some(0)
    }

    fn report_visibility(self: &Rc<Self>) {
        let window = self.clone();
        let executor = &self.resources.executor;
        let callbacks = &self.state.callbacks;
        callbacks.report_visibility(executor, move || window.visibility());
    }

    fn handle_gpui_events(
        self: &Rc<Self>,
        handle: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> Option<isize> {
        if wparam.0 != self.resources.validation_number {
            return None;
        }
        match message {
            WM_GPUI_FORCE_UPDATE_WINDOW => self.draw_window(handle, true),
            #[cfg(feature = "d3d11")]
            WM_GPUI_GPU_DEVICE_LOST => self.handle_device_lost(lparam),
            WM_GPUI_START_EXTERNAL_DRAG => self.handle_start_external_drag(handle),
            WM_GPUI_START_WINDOW_DRAG => {
                self.start_window_drag(handle, lparam.0 as u32);
                Some(0)
            }
            WM_GPUI_SHOW_WINDOW_MENU => {
                self.show_system_menu(handle, lparam);
                Some(0)
            }
            _ => unreachable!(),
        }
    }

    fn start_window_drag(&self, handle: HWND, hit: u32) {
        if self.state.is_fullscreen() || !is_window_presentable(handle) {
            return;
        }
        // SAFETY: The HWND belongs to the receiving UI thread. Give the
        // native frame the press without redispatching it through GPUI.
        unsafe {
            if GetKeyState(VK_LBUTTON.0.into()) >= 0 {
                return;
            }
            let position = LPARAM(GetMessagePos() as isize);
            if GetCapture() == handle {
                ReleaseCapture().log_err();
            }
            if !self.destroyed.get() {
                DefWindowProcW(handle, WM_NCLBUTTONDOWN, WPARAM(hit as usize), position);
            }
        }
    }

    fn show_system_menu(&self, handle: HWND, screen_position: LPARAM) {
        if self.state.is_fullscreen() || !is_window_presentable(handle) {
            return;
        }
        let maximized = self.state.is_maximized();
        // SAFETY: The menu belongs to this window and no pointers cross the message loop.
        unsafe {
            let menu = GetSystemMenu(handle, false);
            if menu.is_invalid() {
                return;
            }
            // Unlike Alt+Space, TrackPopupMenu doesn't update the system commands.
            for (command, enabled) in [
                (SC_RESTORE, maximized),
                (SC_MOVE, self.is_movable && !maximized),
                (SC_SIZE, self.is_resizable && !maximized),
                (SC_MINIMIZE, self.is_minimizable),
                (SC_MAXIMIZE, self.is_resizable && !maximized),
            ] {
                let state = if enabled {
                    MF_ENABLED
                } else {
                    MF_GRAYED | MF_DISABLED
                };
                let _ = EnableMenuItem(menu, command, MF_BYCOMMAND | state);
            }
            SetMenuDefaultItem(menu, SC_CLOSE, 0).log_err();
            let command = TrackPopupMenu(
                menu,
                TPM_RETURNCMD | TPM_RIGHTBUTTON,
                screen_position.signed_loword().into(),
                screen_position.signed_hiword().into(),
                None,
                handle,
                None,
            );
            if command.0 != 0 && !self.destroyed.get() {
                PostMessageW(
                    Some(handle),
                    WM_SYSCOMMAND,
                    WPARAM(command.0 as usize),
                    LPARAM(0),
                )
                .log_err();
            }
        }
    }

    fn handle_start_external_drag(self: &Rc<Self>, handle: HWND) -> Option<isize> {
        let drag = self.state.pending_external_drag.take()?;
        let has_files = drag.formats.iter().any(|&(id, _)| id == CF_HDROP.0 as u32);
        self.state.is_dragging_text.set(!has_files);
        start_external_drag(handle, drag).log_err();
        self.state.is_dragging_text.set(false);
        // GPUI handed its drag to the platform when it accepted this drag, and only `Ended`
        // gives it back. When this message is handled in a nested message loop while the
        // input callback is running, deliver `Ended` once that update completes instead.
        let ended = PlatformInput::FileDrop(FileDropEvent::Ended);
        let input = &self.state.callbacks.input;
        if input.with(|callback| callback(ended.clone())).is_none() {
            let this = self.clone();
            self.resources
                .executor
                .spawn(async move {
                    let input = &this.state.callbacks.input;
                    if input.with(|callback| callback(ended)).is_none() {
                        log::error!("dropped FileDropEvent::Ended: input callback is in use");
                    }
                })
                .detach();
        }
        Some(0)
    }

    #[cfg(feature = "d3d11")]
    fn handle_device_lost(&self, lparam: LPARAM) -> Option<isize> {
        if lparam.0 == 0 {
            return None;
        }
        let graphics = lparam.0 as *const GraphicsSession;
        // The sender keeps the graphics handle alive for the synchronous message.
        let graphics = unsafe { &*graphics };
        self.state.renderer.borrow_mut().recover(graphics);
        // Make sure the first `draw_window` after recovery (whether it comes
        // from the forced WM_GPUI_FORCE_UPDATE_WINDOW or a stray WM_PAINT in
        // between) is treated as a forced render so it both clears
        // `skip_draws` and bypasses the view cache.
        self.state.force_render_pending.set(true);
        Some(0)
    }

    fn handle_dm_pointer_hit_test(&self, wparam: WPARAM) -> Option<isize> {
        self.state.direct_manipulation.on_pointer_hit_test(wparam);
        None
    }

    #[inline]
    fn draw_window(&self, handle: HWND, force_render: bool) -> Option<isize> {
        let Some(_guard) = self.resources.draw_coordinator.try_begin_draw() else {
            log::debug!("deferring re-entrant draw of window {handle:?}");
            if force_render {
                self.state.force_render_pending.set(true);
            }
            // Validate the region so a nested message pump doesn't keep
            // re-dispatching WM_PAINT for the still-invalid region in a busy
            // loop until the in-progress draw unwinds. The vsync worker
            // invalidates the window again for the requested frame, so the
            // deferred frame still gets drawn, at most one vsync late. A window
            // that stops being presentable keeps the request until it is shown.
            unsafe { ValidateRect(Some(handle), None).ok().log_err() };
            self.request_vsync_frame();
            return Some(0);
        };
        self.state.callbacks.request_frame.with(|request_frame| {
            // Validate before the frame. If the vsync worker invalidates the window
            // during the frame, for a frame requested meanwhile, that invalidation
            // must survive to deliver another WM_PAINT.
            // SAFETY: `handle` is this live window, which is handling a message.
            unsafe { ValidateRect(Some(handle), None).ok().log_err() };

            self.state.direct_manipulation.update();

            let events = self.state.direct_manipulation.drain_events();
            if !events.is_empty() {
                self.state.callbacks.input.with(|callback| {
                    for event in events {
                        callback(event);
                    }
                });
            }
            // Direct Manipulation advances a touchpad gesture only when `update`
            // runs, so keep requesting frames while a gesture or its inertia runs.
            if self.state.direct_manipulation.needs_updates() {
                self.request_vsync_frame();
            }

            let force_render = force_render || self.state.force_render_pending.take();
            if force_render {
                // Re-enable drawing after a device loss recovery. The forced render
                // will rebuild the scene with fresh atlas textures.
                self.state.renderer.borrow_mut().mark_drawable();
            }
            let (signal_at, signal_source) = self.state.frame_signal.take().map_or(
                (None, FrameRequestSource::NativeCallback),
                |(at, source)| (Some(at), source),
            );
            request_frame(RequestFrameOptions {
                bypass_inactive_throttling: false,
                require_presentation: false,
                force_render,
                signal_at,
                signal_source,
            });
            self.redraw_held_frame(request_frame);
        })?;
        self.update_ime_enabled(handle);

        Some(0)
    }

    #[inline]
    fn parse_char_message(&self, wparam: WPARAM) -> Option<String> {
        let code_point = wparam.loword();

        // https://www.unicode.org/versions/Unicode16.0.0/core-spec/chapter-3/#G2630
        match code_point {
            0xD800..=0xDBFF => {
                // High surrogate, wait for low surrogate
                self.state.pending_surrogate.set(Some(code_point));
                None
            }
            0xDC00..=0xDFFF => {
                if let Some(high_surrogate) = self.state.pending_surrogate.take() {
                    // Low surrogate, combine with pending high surrogate
                    String::from_utf16(&[high_surrogate, code_point]).ok()
                } else {
                    // Invalid low surrogate without a preceding high surrogate
                    log::warn!(
                        "Received low surrogate without a preceding high surrogate: {code_point:x}"
                    );
                    None
                }
            }
            _ => {
                self.state.pending_surrogate.set(None);
                char::from_u32(code_point as u32)
                    .filter(|c| !c.is_control())
                    .map(|c| c.to_string())
            }
        }
    }

    /// Clear the hidden flag and restore the cursor immediately
    fn restore_cursor_after_hide(&self) {
        if let Some(platform) = self.resources.platform.upgrade()
            && platform.restore_cursor_visibility()
        {
            self.apply_cursor(platform.cursor_handle());
        }
    }

    fn start_tracking_mouse(&self, handle: HWND, flags: TRACKMOUSEEVENT_FLAGS) {
        // Windows tracks either the client area or the frame. The first move in the other one
        // comes before the leave message for the last one, and it can be the only move there.
        if self.state.mouse_tracking.replace(Some(flags)) != Some(flags) {
            unsafe {
                TrackMouseEvent(&mut TRACKMOUSEEVENT {
                    cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                    dwFlags: flags,
                    hwndTrack: handle,
                    dwHoverTime: HOVER_DEFAULT,
                })
                .log_err()
            };
        }
        self.state.mouse_exit_sent.set(false);
        if !self.state.hovered.replace(true) {
            let callbacks = &self.state.callbacks;
            callbacks
                .hover_status_change
                .with(|callback| callback(true));
        }
    }

    pub(super) fn with_input_handler<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&mut PlatformInputHandler) -> R,
    {
        self.state.callbacks.input_handler.with(f)
    }

    fn with_input_handler_and_scale_factor<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&mut PlatformInputHandler, f32) -> Option<R>,
    {
        self.with_input_handler(|handler| f(handler, self.state.scale_factor.get()))
            .flatten()
    }
}

struct ImeContext {
    hwnd: HWND,
    himc: HIMC,
}

impl ImeContext {
    fn get(hwnd: HWND) -> Option<Self> {
        let himc = unsafe { ImmGetContext(hwnd) };
        if himc.is_invalid() {
            return None;
        }
        Some(Self { hwnd, himc })
    }
}

impl std::ops::Deref for ImeContext {
    type Target = HIMC;
    fn deref(&self) -> &HIMC {
        &self.himc
    }
}

impl Drop for ImeContext {
    fn drop(&mut self) {
        unsafe {
            ImmReleaseContext(self.hwnd, self.himc).ok().log_err();
        }
    }
}

#[derive(Default)]
pub(super) struct PressedKeyNames {
    names: FxHashMap<u32, String>,
}

impl PressedKeyNames {
    fn physical_key(vkey: VIRTUAL_KEY, lparam: LPARAM) -> u32 {
        // The layout can change a virtual key; the scan code and extended bit stay the same.
        let scan = lparam.hiword() & 0x01ff;
        if scan & 0xff != 0 {
            u32::from(scan)
        } else {
            // Some synthetic messages have no scan code.
            0x1_0000 | u32::from(vkey.0)
        }
    }

    fn resolve(
        &mut self,
        vkey: VIRTUAL_KEY,
        lparam: LPARAM,
        pressed: bool,
        modifiers: Modifiers,
        parsed: Option<(Keystroke, bool)>,
    ) -> Option<(Keystroke, bool)> {
        let physical_key = Self::physical_key(vkey, lparam);
        if pressed {
            if lparam.0 & (1 << 30) == 0 {
                if let Some((keystroke, _)) = &parsed {
                    self.names.insert(physical_key, keystroke.key.clone());
                } else {
                    self.names.remove(&physical_key);
                }
            }
            return parsed;
        }

        let original = self.names.remove(&physical_key);
        match (parsed, original) {
            (Some((mut keystroke, prefer_character_input)), Some(key)) => {
                keystroke.key = key;
                Some((keystroke, prefer_character_input))
            }
            (None, Some(key)) => Some((
                Keystroke {
                    modifiers,
                    key,
                    key_char: None,
                },
                false,
            )),
            (parsed, None) => parsed,
        }
    }

    fn clear(&mut self) {
        self.names.clear();
    }
}

fn handle_key_event<F>(
    wparam: WPARAM,
    lparam: LPARAM,
    state: &WindowsWindowState,
    pressed: bool,
    f: F,
) -> Option<PlatformInput>
where
    F: FnOnce(Keystroke, bool) -> PlatformInput,
{
    let virtual_key = VIRTUAL_KEY(wparam.loword());
    let modifiers = current_modifiers();

    match virtual_key {
        VK_SHIFT | VK_CONTROL | VK_MENU | VK_LMENU | VK_RMENU | VK_LWIN | VK_RWIN => {
            if state
                .last_reported_modifiers
                .get()
                .is_some_and(|prev_modifiers| prev_modifiers == modifiers)
            {
                return None;
            }
            state.last_reported_modifiers.set(Some(modifiers));
            Some(PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                modifiers,
                capslock: current_capslock(),
            }))
        }
        VK_PACKET => None,
        VK_CAPITAL => {
            let capslock = current_capslock();
            if state
                .last_reported_capslock
                .get()
                .is_some_and(|prev_capslock| prev_capslock == capslock)
            {
                return None;
            }
            state.last_reported_capslock.set(Some(capslock));
            Some(PlatformInput::ModifiersChanged(ModifiersChangedEvent {
                modifiers,
                capslock,
            }))
        }
        vkey => {
            let parsed = parse_normal_key(vkey, lparam, modifiers);
            let (keystroke, prefer_character_input) = state
                .pressed_key_names
                .borrow_mut()
                .resolve(vkey, lparam, pressed, modifiers, parsed)?;
            Some(f(keystroke, prefer_character_input))
        }
    }
}

/// The caret in physical pixels, rounded the way quads are painted.
pub(super) fn ime_caret_rect(bounds: Bounds<Pixels>, scale_factor: f32) -> RECT {
    let snap = |edge: Pixels| (edge.as_f32() * scale_factor).round() as i32;
    let (left, top) = (snap(bounds.left()), snap(bounds.top()));
    RECT {
        left,
        top,
        right: snap(bounds.right()).max(left + 1),
        bottom: snap(bounds.bottom()).max(top + 1),
    }
}

/// Why an input method asks for the text of the field.
#[derive(Clone, Copy)]
enum ImeTextRequest {
    /// `IMR_DOCUMENTFEED`: for context.
    DocumentFeed,
    /// `IMR_RECONVERTSTRING`: to convert the composition or the selection again.
    Reconvert,
}

/// The text around the composition, or around the selection without one.
struct ImeText {
    header: RECONVERTSTRING,
    utf16: Vec<u16>,
    /// Where `utf16` starts in the document.
    start: usize,
    composition: Range<usize>,
}

impl ImeText {
    fn read(input_handler: &mut PlatformInputHandler, request: ImeTextRequest) -> Option<Self> {
        const SURROUNDING_UTF16_LIMIT: usize = 64;
        let selection = input_handler.selected_text_range(true)?.range;
        let marked = input_handler.marked_text_range();
        let composition = marked.clone().unwrap_or_else(|| selection.clone());
        match request {
            ImeTextRequest::DocumentFeed => {}
            ImeTextRequest::Reconvert if composition.is_empty() => return None,
            ImeTextRequest::Reconvert => {}
        }
        let target = if marked.is_some() {
            let start = selection.start.clamp(composition.start, composition.end);
            start..selection.end.clamp(start, composition.end)
        } else {
            composition.clone()
        };
        let mut requested = composition.start.saturating_sub(SURROUNDING_UTF16_LIMIT)
            ..composition.end.saturating_add(SURROUNDING_UTF16_LIMIT);
        if let Some(len) = input_handler.text_length_utf16() {
            if composition.end > len {
                return None;
            }
            requested.end = requested.end.min(len);
        }
        let mut adjusted = None;
        let text = input_handler.text_for_range(requested.clone(), &mut adjusted)?;
        let actual = adjusted.unwrap_or(requested);
        let start = actual.start;
        let utf16: Vec<u16> = text
            .encode_utf16()
            .map(|unit| if unit == 0 { u16::from(b' ') } else { unit })
            .collect();
        let header = encode_reconvert_string(&utf16, actual, composition.clone(), target)?;
        Some(Self {
            header,
            utf16,
            start,
            composition,
        })
    }
}

/// Converts a client-space caret rectangle and client rectangle into the screen-space fields
/// expected by `IMECHARPOSITION`.
fn ime_char_position_from_rects(
    caret: RECT,
    client_rect: RECT,
    client_origin: POINT,
) -> Option<(POINT, u32, RECT)> {
    let pt = POINT {
        x: client_origin.x.checked_add(caret.left)?,
        y: client_origin.y.checked_add(caret.top)?,
    };
    let line_height = u32::try_from(caret.bottom.checked_sub(caret.top)?).ok()?;
    let document_rect = RECT {
        left: client_origin.x.checked_add(client_rect.left)?,
        top: client_origin.y.checked_add(client_rect.top)?,
        right: client_origin.x.checked_add(client_rect.right)?,
        bottom: client_origin.y.checked_add(client_rect.bottom)?,
    };
    Some((pt, line_height, document_rect))
}

/// Builds a `RECONVERTSTRING` header for a UTF-16 surrounding-text slice covering `actual`.
///
/// Per Win32 contract on Unicode windows, length fields (`dwStrLen`, `dwCompStrLen`,
/// `dwTargetStrLen`) are UTF-16 code units excluding the trailing NUL, while offset fields
/// (`dwStrOffset`, `dwCompStrOffset`, `dwTargetStrOffset`) are byte offsets. `dwCompStrOffset` and
/// `dwTargetStrOffset` are relative to the start of the string at `dwStrOffset`.
fn encode_reconvert_string(
    utf16: &[u16],
    actual: Range<usize>,
    comp: Range<usize>,
    target: Range<usize>,
) -> Option<RECONVERTSTRING> {
    if actual.end.checked_sub(actual.start)? != utf16.len() {
        return None;
    }
    if comp.start < actual.start || comp.end > actual.end || comp.start > comp.end {
        return None;
    }
    if target.start < comp.start || target.end > comp.end || target.start > target.end {
        return None;
    }

    let unit_bytes = std::mem::size_of::<u16>();
    let header_bytes = std::mem::size_of::<RECONVERTSTRING>();
    let str_bytes = utf16.len().checked_add(1)?.checked_mul(unit_bytes)?;
    let total_bytes = header_bytes.checked_add(str_bytes)?;
    let dw_size = u32::try_from(total_bytes).ok()?;
    let _ = isize::try_from(total_bytes).ok()?;

    let comp_offset_bytes = (comp.start - actual.start).checked_mul(unit_bytes)?;
    let target_offset_bytes = (target.start - actual.start).checked_mul(unit_bytes)?;

    Some(RECONVERTSTRING {
        dwSize: dw_size,
        dwVersion: 0,
        dwStrLen: u32::try_from(utf16.len()).ok()?,
        dwStrOffset: u32::try_from(header_bytes).ok()?,
        dwCompStrLen: u32::try_from(comp.end - comp.start).ok()?,
        dwCompStrOffset: u32::try_from(comp_offset_bytes).ok()?,
        dwTargetStrLen: u32::try_from(target.end - target.start).ok()?,
        dwTargetStrOffset: u32::try_from(target_offset_bytes).ok()?,
    })
}

/// Reads the range that an input method chose for `IMR_CONFIRMRECONVERTSTRING`, in UTF-16 units of
/// the string of `fed_len` units that it was given. `None` for a header that doesn't fit it.
fn confirmed_reconvert_range(header: &RECONVERTSTRING, fed_len: usize) -> Option<Range<usize>> {
    let unit_bytes = std::mem::size_of::<u16>();
    let string_start = header.dwStrOffset as usize;
    let string_len = header.dwStrLen as usize;
    let string_end = string_start.checked_add(string_len.checked_mul(unit_bytes)?)?;
    if string_len != fed_len
        || string_start < std::mem::size_of::<RECONVERTSTRING>()
        || string_end > header.dwSize as usize
    {
        return None;
    }
    let range = |offset: u32, len: u32| {
        let offset = offset as usize;
        let start = offset / unit_bytes;
        let end = start.checked_add(len as usize)?;
        offset.is_multiple_of(unit_bytes).then_some(start..end)
    };
    let composition = range(header.dwCompStrOffset, header.dwCompStrLen)?;
    let target = range(header.dwTargetStrOffset, header.dwTargetStrLen)?;
    (composition.end <= string_len
        && composition.start <= target.start
        && target.end <= composition.end)
        .then_some(composition)
}

fn finish_ime_composition(handle: HWND, action: NOTIFY_IME_INDEX) {
    if let Some(ctx) = ImeContext::get(handle) {
        unsafe { ImmNotifyIME(*ctx, NI_COMPOSITIONSTR, action, 0) }
            .ok()
            .log_err();
    }
}

fn parse_ime_composition_string(ctx: HIMC, comp_type: IME_COMPOSITION_STRING) -> Option<Vec<u16>> {
    let bytes = read_ime_composition(ctx, comp_type)?;
    Some(utf16_from_bytes(&bytes))
}

fn read_ime_composition(ctx: HIMC, comp_type: IME_COMPOSITION_STRING) -> Option<Vec<u8>> {
    read_sized(|buffer| {
        let (ptr, len) = match buffer {
            Some(buffer) => (Some(buffer.as_mut_ptr().cast()), buffer.len() as u32),
            None => (None, 0),
        };
        // SAFETY: `ptr` is either null with a length of 0, or points to `len` writable bytes
        // that outlive the call.
        unsafe { ImmGetCompositionStringW(ctx, comp_type, ptr, len) }
    })
}

/// Asks `read` for a size in bytes, then calls it again with a buffer of that size.
///
/// `read` returns what `ImmGetCompositionStringW` does: a number of bytes, or a negative
/// `IMM_ERROR_*` code, for which this returns `None`.
fn read_sized(mut read: impl FnMut(Option<&mut [u8]>) -> i32) -> Option<Vec<u8>> {
    let size = usize::try_from(read(None)).ok()?;
    let mut bytes = vec![0; size];
    if size > 0 {
        let written = usize::try_from(read(Some(&mut bytes))).ok()?;
        bytes.truncate(written);
    }
    Some(bytes)
}

fn utf16_from_bytes(bytes: &[u8]) -> Vec<u16> {
    let (units, _) = bytes.as_chunks();
    units.iter().copied().map(u16::from_ne_bytes).collect()
}

#[inline]
fn retrieve_composition_cursor_position(ctx: HIMC) -> usize {
    // SAFETY: `ctx` is an active IME context owned by the current `ImeContext` guard.
    usize::try_from(unsafe { ImmGetCompositionStringW(ctx, GCS_CURSORPOS, None, 0) })
        .unwrap_or(usize::MAX)
}

/// What to select in a composition of `length` UTF-16 units: the clause that the input method is
/// converting, or else the caret.
fn composition_selection(attributes: &[u8], cursor: usize, length: usize) -> Range<usize> {
    let is_target = |attribute: &u8| {
        [ATTR_TARGET_CONVERTED, ATTR_TARGET_NOTCONVERTED].contains(&u32::from(*attribute))
    };
    if let Some(start) = attributes.iter().position(is_target) {
        let clause = attributes[start..].iter().take_while(|a| is_target(a));
        let end = (start + clause.count()).min(length);
        // If the whole text is marked, there is no other clause to tell it from.
        if start < end && end - start < length {
            return start..end;
        }
    }

    // Keep the cursor adjacent to the inserted text by only using the suggested position
    // if it's adjacent to unconverted text.
    let is_input = |index: usize| attributes.get(index) == Some(&(ATTR_INPUT as u8));
    let is_next_to_input = is_input(cursor) || cursor > 0 && is_input(cursor - 1);
    let caret = if is_next_to_input { cursor } else { length };
    caret..caret
}

fn hidden_titlebar_getobject_result(hide_title_bar: bool, lparam: LPARAM) -> Option<isize> {
    if hide_title_bar && (lparam.0 as i32) == OBJID_TITLEBAR.0 {
        Some(E_NOINTERFACE.0 as isize)
    } else {
        None
    }
}

pub(super) fn notify_frame_changed(handle: HWND) {
    unsafe {
        SetWindowPos(
            handle,
            None,
            0,
            0,
            0,
            0,
            SWP_FRAMECHANGED
                | SWP_NOACTIVATE
                | SWP_NOCOPYBITS
                | SWP_NOMOVE
                | SWP_NOOWNERZORDER
                | SWP_NOREPOSITION
                | SWP_NOSENDCHANGING
                | SWP_NOSIZE
                | SWP_NOZORDER,
        )
        .log_err();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        POINT, RECONVERTSTRING, RECT, confirmed_reconvert_range, encode_reconvert_string,
        hidden_titlebar_getobject_result, ime_caret_rect, ime_char_position_from_rects, read_sized,
        utf16_from_bytes,
    };
    use gpui::{Bounds, point, px, size};
    use windows::Win32::{
        Foundation::{E_NOINTERFACE, LPARAM},
        UI::{
            Input::Ime::{IMM_ERROR_GENERAL, IMM_ERROR_NODATA},
            WindowsAndMessaging::{OBJID_CLIENT, OBJID_TITLEBAR},
        },
    };

    #[test]
    fn ime_char_position_converts_rects_to_screen_coordinates() {
        let caret = RECT {
            left: 30,
            top: 40,
            right: 45,
            bottom: 64,
        };
        let client = RECT {
            left: 0,
            top: 0,
            right: 800,
            bottom: 600,
        };
        let origin = POINT { x: 100, y: 200 };
        let (pt, line_height, doc) = ime_char_position_from_rects(caret, client, origin).unwrap();
        assert_eq!(pt, POINT { x: 130, y: 240 });
        assert_eq!(line_height, 24);
        assert_eq!(
            doc,
            RECT {
                left: 100,
                top: 200,
                right: 900,
                bottom: 800,
            }
        );

        let inverted = RECT {
            left: 10,
            top: 50,
            right: 20,
            bottom: 40,
        };
        assert!(ime_char_position_from_rects(inverted, client, origin).is_none());
        assert!(ime_char_position_from_rects(caret, client, POINT { x: i32::MAX, y: 0 }).is_none());
    }

    #[test]
    fn reconvert_string_encoding_uses_utf16_lengths_and_byte_offsets() {
        // "ab😀cd" -> UTF-16 length 6 (emoji occupies units 2..4).
        let text: Vec<u16> = "ab😀cd".encode_utf16().collect();
        assert_eq!(text.len(), 6);
        let header = encode_reconvert_string(&text, 10..16, 12..16, 14..16).unwrap();
        let header_size = std::mem::size_of::<RECONVERTSTRING>() as u32;
        assert_eq!(header.dwVersion, 0);
        assert_eq!(header.dwStrOffset, header_size);
        assert_eq!(header.dwStrLen, 6);
        assert_eq!(header.dwSize, header_size + (6 + 1) * 2);
        assert_eq!(header.dwCompStrOffset, 2 * 2);
        assert_eq!(header.dwCompStrLen, 4);
        assert_eq!(header.dwTargetStrOffset, 4 * 2);
        assert_eq!(header.dwTargetStrLen, 2);
        assert_eq!(confirmed_reconvert_range(&header, 6), Some(2..6));
        assert_eq!(confirmed_reconvert_range(&header, 5), None);

        // Reject invalid ranges.
        assert!(encode_reconvert_string(&text, 10..15, 12..15, 12..15).is_none());
        assert!(encode_reconvert_string(&text, 10..16, 9..16, 10..16).is_none());
        assert!(encode_reconvert_string(&text, 10..16, 12..14, 11..14).is_none());
        assert!(encode_reconvert_string(&text, 10..16, 12..14, 12..15).is_none());
    }

    #[test]
    fn confirm_reconvert_string_rejects_malformed_headers() {
        let valid = encode_reconvert_string(&[b'a' as u16; 4], 0..4, 1..3, 1..2).unwrap();
        assert_eq!(confirmed_reconvert_range(&valid, 4), Some(1..3));

        // Too-small dwSize (truncates the UTF-16 string itself).
        let mut bad = valid;
        bad.dwSize -= 4;
        assert_eq!(confirmed_reconvert_range(&bad, 4), None);

        // Odd byte offset for comp string.
        let mut bad = valid;
        bad.dwCompStrOffset = 3;
        assert_eq!(confirmed_reconvert_range(&bad, 4), None);

        // Odd byte offset for target string.
        let mut bad = valid;
        bad.dwTargetStrOffset = 3;
        assert_eq!(confirmed_reconvert_range(&bad, 4), None);

        // Target outside comp.
        let mut bad = valid;
        bad.dwTargetStrOffset = 0;
        bad.dwTargetStrLen = 1;
        assert_eq!(confirmed_reconvert_range(&bad, 4), None);

        // Comp extends past dwStrLen.
        let mut bad = valid;
        bad.dwCompStrLen = 4;
        assert_eq!(confirmed_reconvert_range(&bad, 4), None);

        // Header offset smaller than struct size.
        let mut bad = valid;
        bad.dwStrOffset = 4;
        assert_eq!(confirmed_reconvert_range(&bad, 4), None);
    }

    #[test]
    fn ime_caret_rect_matches_the_painted_pixels() {
        for scale in [1.0, 1.25, 1.5, 2.0] {
            for step in 0..40 {
                let x = 10.0 + step as f32 * 0.13;
                let bounds = Bounds::new(point(px(x), px(x + 7.3)), size(px(1.0), px(17.2)));
                let rect = ime_caret_rect(bounds, scale);
                for (reported, painted) in [
                    (rect.left, bounds.left()),
                    (rect.top, bounds.top()),
                    (rect.right, bounds.right()),
                    (rect.bottom, bounds.bottom()),
                ] {
                    assert!((reported as f32 / scale - painted.as_f32()).abs() <= 0.51 / scale);
                }
            }
        }
    }

    #[test]
    fn test_hidden_titlebar_suppresses_native_titlebar_getobject() {
        let sign_extended = LPARAM(OBJID_TITLEBAR.0 as isize);
        assert_eq!(
            hidden_titlebar_getobject_result(true, sign_extended),
            Some(E_NOINTERFACE.0 as isize)
        );
        assert!(hidden_titlebar_getobject_result(true, sign_extended).unwrap() < 0);

        // Some callers zero-extend the 32-bit object ID into LPARAM on 64-bit Windows.
        let zero_extended = LPARAM(OBJID_TITLEBAR.0 as u32 as isize);
        assert_eq!(
            hidden_titlebar_getobject_result(true, zero_extended),
            Some(E_NOINTERFACE.0 as isize)
        );

        // Native titlebar windows keep the system TitleBar UIA proxy.
        assert_eq!(hidden_titlebar_getobject_result(false, sign_extended), None);

        // Client-area AccessKit queries pass through untouched.
        let client_objid = LPARAM(OBJID_CLIENT.0 as isize);
        let uia_root_objid = LPARAM(-25);
        assert_eq!(hidden_titlebar_getobject_result(true, client_objid), None);
        assert_eq!(hidden_titlebar_getobject_result(true, uia_root_objid), None);
    }

    #[test]
    fn test_ime_composition_errors_are_not_sizes() {
        for error in [IMM_ERROR_NODATA, IMM_ERROR_GENERAL] {
            assert_eq!(read_sized(|_| error), None);
            assert_eq!(
                read_sized(|buffer| if buffer.is_some() { error } else { 4 }),
                None
            );
        }

        // An empty composition is still reported, so that it clears the marked text.
        assert_eq!(read_sized(|_| 0), Some(Vec::new()));
    }

    #[test]
    fn test_ime_composition_keeps_only_the_bytes_written() {
        let read = read_sized(|buffer| {
            let Some(buffer) = buffer else {
                return 6;
            };
            buffer[..2].copy_from_slice(&[1, 2]);
            2
        });
        assert_eq!(read, Some(vec![1, 2]));
    }

    #[test]
    fn test_ime_composition_text_decodes_from_unaligned_bytes() {
        let mut bytes = vec![0xff];
        bytes.extend("にほ".encode_utf16().flat_map(u16::to_ne_bytes));
        let text = utf16_from_bytes(&bytes[1..]);
        assert_eq!(String::from_utf16(&text).unwrap(), "にほ");
    }

    #[test]
    fn ime_composition_text_drops_half_a_character_and_ignores_a_length_that_is_too_large() {
        assert_eq!(utf16_from_bytes(b"A\0B\0C"), [0x41, 0x42]);
        let read = read_sized(|buffer| if buffer.is_some() { 8 } else { 4 });
        assert_eq!(read, Some(vec![0; 4]));
    }

    #[test]
    fn duplicate_minimize_preserves_request_frame_callback() -> anyhow::Result<()> {
        use std::cell::Cell;
        use std::rc::Rc;

        use gpui::{
            AppContext, Application, Bounds, Empty, QuitMode, RequestFrameOptions, WindowBounds,
            WindowOptions, px, size,
        };
        use windows::Win32::{
            Foundation::{HWND, LPARAM, WPARAM},
            UI::WindowsAndMessaging::{SIZE_MINIMIZED, SIZE_RESTORED, WM_SIZE},
        };

        let _desktop = crate::WindowsPlatform::lock_desktop_for_test();
        let platform = Rc::new(crate::WindowsPlatform::for_window_tests()?);
        let calls = Rc::new(Cell::new(0usize));
        let outcome = Rc::new(Cell::new(None));

        Application::with_platform(platform.clone()).run({
            let calls = calls.clone();
            let outcome = outcome.clone();
            move |cx| {
                cx.set_quit_mode(QuitMode::Explicit);
                let bounds = Bounds::centered(None, size(px(400.), px(300.)), cx);
                let options = WindowOptions {
                    window_bounds: Some(WindowBounds::Windowed(bounds)),
                    show: false,
                    ..Default::default()
                };
                let window = cx.open_window(options, |_, cx| cx.new(|_| Empty));
                cx.spawn(async move |cx| {
                    let handle = window.await.expect("hidden window did not open");
                    let hwnd = cx.update(|cx| {
                        handle
                            .update(cx, |_, window, _| {
                                use raw_window_handle::{HasWindowHandle, RawWindowHandle};
                                let RawWindowHandle::Win32(raw) =
                                    HasWindowHandle::window_handle(window).unwrap().as_raw()
                                else {
                                    unreachable!();
                                };
                                HWND(raw.hwnd.get() as _)
                            })
                            .unwrap()
                    });
                    let inner = platform.window_for_test(hwnd).unwrap();
                    let count = calls.clone();
                    inner.state.callbacks.request_frame.set(Box::new(move |_| {
                        count.set(count.get() + 1);
                    }));

                    inner.handle_msg(hwnd, WM_SIZE, WPARAM(SIZE_MINIMIZED as usize), LPARAM(0));
                    let saved_after_first = inner.state.restore_from_minimized.take();
                    let releases_buffers = || inner.state.buffer_release.borrow().is_hidden();
                    let has_after_first = saved_after_first.is_some() && releases_buffers();
                    inner.state.restore_from_minimized.set(saved_after_first);

                    inner.handle_msg(hwnd, WM_SIZE, WPARAM(SIZE_MINIMIZED as usize), LPARAM(0));
                    let saved_after_second = inner.state.restore_from_minimized.take();
                    let has_after_second = saved_after_second.is_some();
                    inner.state.restore_from_minimized.set(saved_after_second);

                    inner.handle_msg(hwnd, WM_SIZE, WPARAM(SIZE_RESTORED as usize), LPARAM(0));
                    let has_restored = inner
                        .state
                        .callbacks
                        .request_frame
                        .with(|callback| callback(RequestFrameOptions::default()))
                        .is_some()
                        && !releases_buffers();

                    // The message can also arrive while a frame runs.
                    let request_frame = &inner.state.callbacks.request_frame;
                    request_frame.with(|_| {
                        inner.handle_msg(hwnd, WM_SIZE, WPARAM(SIZE_MINIMIZED as usize), LPARAM(0))
                    });
                    let kept = request_frame.is_some();

                    outcome.set(Some((
                        has_after_first,
                        has_after_second,
                        has_restored,
                        kept,
                    )));
                    cx.update(|cx| cx.quit());
                })
                .detach();
            }
        });

        assert_eq!(outcome.take(), Some((true, true, true, true)));
        assert_eq!(calls.get(), 1);
        Ok(())
    }

    #[test]
    fn the_system_cannot_move_a_window_that_is_not_movable() {
        use super::should_suppress_syscommand;
        use windows::Win32::{
            Foundation::WPARAM,
            UI::WindowsAndMessaging::{HTCAPTION, SC_CLOSE, SC_MOVE},
        };

        for command in [SC_MOVE, SC_MOVE | HTCAPTION] {
            let command = WPARAM(command as usize);
            assert!(should_suppress_syscommand(command, LPARAM(0), false));
            assert!(!should_suppress_syscommand(command, LPARAM(0), true));
        }
        let close = WPARAM(SC_CLOSE as usize);
        assert!(!should_suppress_syscommand(close, LPARAM(0), false));
    }
}

#[cfg(test)]
mod pressed_key_names_tests {
    use super::{LPARAM, PressedKeyNames};
    use gpui::{Keystroke, Modifiers};
    use windows::Win32::UI::Input::KeyboardAndMouse::{VK_1, VK_2, VK_END, VK_NUMPAD1, VK_RETURN};

    #[test]
    fn release_keeps_the_first_press_name_and_uses_current_modifiers() {
        let mut keys = PressedKeyNames::default();
        let press = LPARAM(1 | (0x02 << 16));
        let repeat = LPARAM(press.0 | (1 << 30));
        let release = LPARAM(press.0 | (3 << 30));
        let stroke = |key| Some((Keystroke::parse(key).unwrap(), false));
        let mods = Modifiers::none();

        assert!(keys.resolve(VK_1, press, true, mods, stroke("!")).is_some());
        let repeated = keys
            .resolve(VK_1, repeat, true, mods, stroke("1"))
            .unwrap()
            .0;
        assert_eq!(repeated.key, "1");

        assert!(
            keys.resolve(VK_2, LPARAM(1 | (0x03 << 16)), true, mods, stroke("2"))
                .is_some()
        );
        let released = keys
            .resolve(VK_1, release, false, Modifiers::control(), stroke("ctrl-1"))
            .unwrap()
            .0;
        assert_eq!(released.key, "!");
        assert_eq!(released.modifiers, Modifiers::control());
        assert_eq!(
            keys.resolve(
                VK_2,
                LPARAM(1 | (0x03 << 16) | (3 << 30)),
                false,
                mods,
                None,
            )
            .unwrap()
            .0
            .key,
            "2"
        );
        assert_eq!(
            keys.resolve(VK_1, release, false, mods, stroke("1"))
                .unwrap()
                .0
                .key,
            "1"
        );
    }

    #[test]
    fn key_names_distinguish_extended_keys_and_survive_a_virtual_key_change() {
        let mut keys = PressedKeyNames::default();
        let mods = Modifiers::none();
        let stroke = |key| Some((Keystroke::parse(key).unwrap(), false));
        let keypad = LPARAM(1 | (0x4f << 16));
        let extended = LPARAM(keypad.0 | (1 << 24));
        assert!(
            keys.resolve(VK_NUMPAD1, keypad, true, mods, stroke("1"))
                .is_some()
        );
        assert!(
            keys.resolve(VK_END, extended, true, mods, stroke("end"))
                .is_some()
        );
        assert_eq!(
            keys.resolve(
                VK_END,
                LPARAM(keypad.0 | (3 << 30)),
                false,
                mods,
                stroke("end"),
            )
            .unwrap()
            .0
            .key,
            "1"
        );
        assert_eq!(
            keys.resolve(VK_END, LPARAM(extended.0 | (3 << 30)), false, mods, None)
                .unwrap()
                .0
                .key,
            "end"
        );

        assert!(
            keys.resolve(VK_1, LPARAM(1), true, mods, stroke("!"))
                .is_some()
        );
        assert!(
            keys.resolve(VK_RETURN, LPARAM(1), true, mods, stroke("enter"))
                .is_some()
        );
        assert_eq!(
            keys.resolve(VK_1, LPARAM(3 << 30), false, mods, stroke("1"))
                .unwrap()
                .0
                .key,
            "!"
        );
        keys.clear();
        assert!(
            keys.resolve(VK_RETURN, LPARAM(3 << 30), false, mods, None)
                .is_none()
        );
    }
}
