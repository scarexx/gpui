use std::cell::{Cell, RefCell};
use std::rc::Rc;

use anyhow::Result;
use gpui::*;
use gpui_util::ResultExt;
use windows::Win32::{
    Foundation::*,
    Graphics::{DirectManipulation::*, Gdi::*},
    System::Com::*,
    UI::{Input::Pointer::*, WindowsAndMessaging::*},
};

use crate::keyboard::current_modifiers;
use crate::touchpad_gesture::{GestureKind, float_equals};
use crate::util::{HiLoWord, logical_point};

/// Default viewport size in pixels. The actual content size doesn't matter
/// because we're using the viewport only for gesture recognition, not for
/// visual output.
const DEFAULT_VIEWPORT_SIZE: i32 = 1000;

pub(super) struct DirectManipulationHandler {
    manager: IDirectManipulationManager,
    update_manager: IDirectManipulationUpdateManager,
    viewport: IDirectManipulationViewport,
    handler_cookie: u32,
    window: HWND,
    scale_factor: Rc<Cell<f32>>,
    /// Whether a touchpad interaction is between its begin and end.
    interacting: Rc<Cell<bool>>,
    pending_events: Rc<RefCell<Vec<PlatformInput>>>,
}

impl DirectManipulationHandler {
    pub(super) fn new(window: HWND, scale_factor: f32) -> Result<Self> {
        unsafe {
            let manager: IDirectManipulationManager =
                CoCreateInstance(&DirectManipulationManager, None, CLSCTX_INPROC_SERVER)?;
            let mut guard = InitGuard::new(window, manager);

            let update_manager: IDirectManipulationUpdateManager =
                guard.manager.GetUpdateManager()?;

            let viewport: IDirectManipulationViewport =
                guard.manager.CreateViewport(None, window)?;
            guard.viewport = Some(viewport);
            let viewport = guard.viewport.as_ref().expect("viewport was just set");

            let configuration = DIRECTMANIPULATION_CONFIGURATION_INTERACTION
                | DIRECTMANIPULATION_CONFIGURATION_TRANSLATION_X
                | DIRECTMANIPULATION_CONFIGURATION_TRANSLATION_Y
                | DIRECTMANIPULATION_CONFIGURATION_TRANSLATION_INERTIA
                | DIRECTMANIPULATION_CONFIGURATION_RAILS_X
                | DIRECTMANIPULATION_CONFIGURATION_RAILS_Y
                | DIRECTMANIPULATION_CONFIGURATION_SCALING;
            viewport.ActivateConfiguration(configuration)?;

            viewport.SetViewportOptions(
                DIRECTMANIPULATION_VIEWPORT_OPTIONS_MANUALUPDATE
                    | DIRECTMANIPULATION_VIEWPORT_OPTIONS_DISABLEPIXELSNAPPING,
            )?;

            let mut rect = RECT {
                left: 0,
                top: 0,
                right: DEFAULT_VIEWPORT_SIZE,
                bottom: DEFAULT_VIEWPORT_SIZE,
            };
            viewport.SetViewportRect(&mut rect)?;

            guard.manager.Activate(window)?;
            guard.activated = true;
            viewport.Enable()?;
            guard.enabled = true;

            let scale_factor = Rc::new(Cell::new(scale_factor));
            let interacting = Rc::new(Cell::new(false));
            let pending_events = Rc::new(RefCell::new(Vec::new()));

            let event_handler: IDirectManipulationViewportEventHandler =
                DirectManipulationEventHandler::new(
                    window,
                    Rc::clone(&scale_factor),
                    Rc::clone(&interacting),
                    Rc::clone(&pending_events),
                )
                .into();

            let handler_cookie = viewport.AddEventHandler(Some(window), &event_handler)?;
            guard.handler_cookie = Some(handler_cookie);

            update_manager.Update(None)?;

            let (manager, viewport, handler_cookie) = guard.finish();

            Ok(Self {
                manager,
                update_manager,
                viewport,
                handler_cookie,
                window,
                scale_factor,
                interacting,
                pending_events,
            })
        }
    }

    pub(super) fn set_scale_factor(&self, scale_factor: f32) {
        self.scale_factor.set(scale_factor);
    }

    pub(super) fn on_pointer_hit_test(&self, wparam: WPARAM) {
        unsafe {
            let pointer_id = wparam.loword() as u32;
            let mut pointer_type = POINTER_INPUT_TYPE::default();
            if GetPointerType(pointer_id, &mut pointer_type).is_ok() && pointer_type == PT_TOUCHPAD
            {
                self.viewport.SetContact(pointer_id).log_err();
            }
        }
    }

    pub(super) fn update(&self) {
        unsafe {
            self.update_manager.Update(None).log_err();
        }
    }

    /// Whether `update` must keep running every frame: during a touchpad
    /// interaction, and while its inertia or the transform reset after it
    /// runs.
    pub(super) fn needs_updates(&self) -> bool {
        // SAFETY: The viewport is live until this handler is dropped.
        let status = unsafe { self.viewport.GetStatus() };
        self.interacting.get()
            || status.is_ok_and(|status| {
                status == DIRECTMANIPULATION_RUNNING || status == DIRECTMANIPULATION_INERTIA
            })
    }

    pub(super) fn drain_events(&self) -> Vec<PlatformInput> {
        std::mem::take(&mut *self.pending_events.borrow_mut())
    }

    #[cfg(test)]
    pub(super) fn new_interaction_handler(&self) -> IDirectManipulationInteractionEventHandler {
        DirectManipulationEventHandler::new(
            self.window,
            self.scale_factor.clone(),
            self.interacting.clone(),
            self.pending_events.clone(),
        )
        .into()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TeardownStep {
    RemoveEventHandler(u32),
    Stop,
    Abandon,
    Deactivate,
}

pub(crate) fn run_teardown(
    handler_cookie: Option<u32>,
    has_viewport: bool,
    enabled: bool,
    activated: bool,
    mut apply: impl FnMut(TeardownStep),
) {
    if has_viewport {
        if let Some(cookie) = handler_cookie {
            apply(TeardownStep::RemoveEventHandler(cookie));
        }
        if enabled {
            apply(TeardownStep::Stop);
        }
        apply(TeardownStep::Abandon);
    }
    if activated {
        apply(TeardownStep::Deactivate);
    }
}

struct InitGuard {
    window: HWND,
    manager: IDirectManipulationManager,
    activated: bool,
    viewport: Option<IDirectManipulationViewport>,
    enabled: bool,
    handler_cookie: Option<u32>,
}

impl InitGuard {
    fn new(window: HWND, manager: IDirectManipulationManager) -> Self {
        Self {
            window,
            manager,
            activated: false,
            viewport: None,
            enabled: false,
            handler_cookie: None,
        }
    }

    fn finish(mut self) -> (IDirectManipulationManager, IDirectManipulationViewport, u32) {
        let manager = self.manager.clone();
        let viewport = self
            .viewport
            .take()
            .expect("viewport initialized before finish");
        let handler_cookie = self
            .handler_cookie
            .take()
            .expect("handler cookie initialized before finish");
        self.enabled = false;
        self.activated = false;
        (manager, viewport, handler_cookie)
    }
}

impl Drop for InitGuard {
    fn drop(&mut self) {
        let has_viewport = self.viewport.is_some();
        run_teardown(
            self.handler_cookie.take(),
            has_viewport,
            self.enabled,
            self.activated,
            |step| {
                // SAFETY: The manager, viewport, and window are valid on the owning UI thread and torn down in COM order.
                unsafe {
                    match step {
                        TeardownStep::RemoveEventHandler(cookie) => {
                            if let Some(viewport) = self.viewport.as_ref() {
                                viewport.RemoveEventHandler(cookie).log_err();
                            }
                        }
                        TeardownStep::Stop => {
                            if let Some(viewport) = self.viewport.as_ref() {
                                viewport.Stop().log_err();
                            }
                        }
                        TeardownStep::Abandon => {
                            if let Some(viewport) = self.viewport.as_ref() {
                                viewport.Abandon().log_err();
                            }
                        }
                        TeardownStep::Deactivate => {
                            self.manager.Deactivate(self.window).log_err();
                        }
                    }
                }
            },
        );
    }
}

impl Drop for DirectManipulationHandler {
    fn drop(&mut self) {
        run_teardown(Some(self.handler_cookie), true, true, true, |step| {
            // SAFETY: The handler owns the active COM manager, viewport, and registered cookie until drop completes.
            unsafe {
                match step {
                    TeardownStep::RemoveEventHandler(cookie) => {
                        self.viewport.RemoveEventHandler(cookie).log_err();
                    }
                    TeardownStep::Stop => {
                        self.viewport.Stop().log_err();
                    }
                    TeardownStep::Abandon => {
                        self.viewport.Abandon().log_err();
                    }
                    TeardownStep::Deactivate => {
                        self.manager.Deactivate(self.window).log_err();
                    }
                }
            }
        });
    }
}

#[windows_core::implement(
    IDirectManipulationViewportEventHandler,
    IDirectManipulationInteractionEventHandler
)]
pub(crate) struct DirectManipulationEventHandler {
    window: HWND,
    scale_factor: Rc<Cell<f32>>,
    interacting: Rc<Cell<bool>>,
    gesture_kind: Cell<GestureKind>,
    last_scale: Cell<f32>,
    last_x_offset: Cell<f32>,
    last_y_offset: Cell<f32>,
    scroll_phase: Cell<TouchPhase>,
    glides: Cell<bool>,
    pending_events: Rc<RefCell<Vec<PlatformInput>>>,
}

#[cfg(test)]
mod lift_tests;

impl DirectManipulationEventHandler {
    fn new(
        window: HWND,
        scale_factor: Rc<Cell<f32>>,
        interacting: Rc<Cell<bool>>,
        pending_events: Rc<RefCell<Vec<PlatformInput>>>,
    ) -> Self {
        Self {
            window,
            scale_factor,
            interacting,
            gesture_kind: Cell::new(GestureKind::None),
            last_scale: Cell::new(1.0),
            last_x_offset: Cell::new(0.0),
            last_y_offset: Cell::new(0.0),
            scroll_phase: Cell::new(TouchPhase::Started),
            glides: Cell::new(false),
            pending_events,
        }
    }

    /// Has the window paint soon, which runs `update` and dispatches the
    /// queued events. Interactions and status changes can arrive outside
    /// `update`, while the window is idle.
    fn request_paint(&self) {
        // SAFETY: The window owns the viewport that calls this handler.
        unsafe { InvalidateRect(Some(self.window), None, false) }
            .ok()
            .log_err();
    }

    /// Ends the scroll when the fingers lift. The inertia that follows belongs
    /// to the same gesture and doesn't end it again.
    fn lift(&self) {
        if self.gesture_kind.get() == GestureKind::Scroll && !self.glides.get() {
            self.end_gesture();
            self.gesture_kind.set(GestureKind::Scroll);
            self.glides.set(true);
        }
    }

    fn end_gesture(&self) {
        if self.glides.take() {
            self.gesture_kind.set(GestureKind::None);
            return;
        }
        let position = self.mouse_position();
        let modifiers = current_modifiers();
        match self.gesture_kind.get() {
            GestureKind::Scroll => {
                self.pending_events
                    .borrow_mut()
                    .push(PlatformInput::Scroll(ScrollEvent {
                        position,
                        delta: ScrollDelta::Pixels(point(px(0.0), px(0.0))),
                        modifiers,
                        touch_phase: TouchPhase::Ended,
                        source: ScrollSource::Pointer,
                    }));
            }
            GestureKind::Pinch => {
                self.pending_events
                    .borrow_mut()
                    .push(PlatformInput::Pinch(PinchEvent {
                        position,
                        delta: 0.0,
                        rotation: Radians::default(),
                        modifiers,
                        phase: TouchPhase::Ended,
                    }));
            }
            GestureKind::None => {}
        }
        self.gesture_kind.set(GestureKind::None);
    }

    fn take_transform_reset(&self) -> bool {
        let needs_reset = self.last_scale.get() != 1.0
            || self.last_x_offset.get() != 0.0
            || self.last_y_offset.get() != 0.0;
        self.last_scale.set(1.0);
        self.last_x_offset.set(0.0);
        self.last_y_offset.set(0.0);
        needs_reset
    }

    #[cfg(test)]
    pub(crate) fn assert_transform_reset_clears_state() {
        let handler = Self::new(
            HWND::default(),
            Rc::new(Cell::new(1.0)),
            Rc::new(Cell::new(false)),
            Rc::new(RefCell::new(Vec::new())),
        );
        assert!(!handler.take_transform_reset());

        for (scale, x_offset, y_offset) in [(1.5, 0.0, 0.0), (1.0, 12.0, 0.0), (1.0, 0.0, -8.0)] {
            handler.last_scale.set(scale);
            handler.last_x_offset.set(x_offset);
            handler.last_y_offset.set(y_offset);

            assert!(handler.take_transform_reset());
            assert_eq!(handler.last_scale.get(), 1.0);
            assert_eq!(handler.last_x_offset.get(), 0.0);
            assert_eq!(handler.last_y_offset.get(), 0.0);
            assert!(!handler.take_transform_reset());
        }
    }

    fn mouse_position(&self) -> Point<Pixels> {
        let scale_factor = self.scale_factor.get();
        unsafe {
            let mut point: POINT = std::mem::zeroed();
            let _ = GetCursorPos(&mut point);
            let _ = ScreenToClient(self.window, &mut point);
            logical_point(point.x as f32, point.y as f32, scale_factor)
        }
    }
}

impl IDirectManipulationViewportEventHandler_Impl for DirectManipulationEventHandler_Impl {
    fn OnViewportStatusChanged(
        &self,
        viewport: windows_core::Ref<'_, IDirectManipulationViewport>,
        current: DIRECTMANIPULATION_STATUS,
        previous: DIRECTMANIPULATION_STATUS,
    ) -> windows_core::Result<()> {
        if current == previous {
            return Ok(());
        }
        self.request_paint();

        // A new gesture interrupted inertia, so end the old sequence.
        if current == DIRECTMANIPULATION_RUNNING && previous == DIRECTMANIPULATION_INERTIA {
            self.end_gesture();
        }

        if current == DIRECTMANIPULATION_INERTIA {
            self.lift();
        }

        if current == DIRECTMANIPULATION_READY {
            self.end_gesture();

            // Reset the content transform so the viewport is ready for the next gesture.
            // ZoomToRect triggers a second RUNNING -> READY cycle, so prevent an infinite loop here.
            if self.take_transform_reset()
                && let Some(viewport) = viewport.as_ref()
            {
                // SAFETY: `viewport` is a valid COM interface passed by Direct Manipulation for the duration of this callback.
                unsafe {
                    viewport
                        .ZoomToRect(
                            0.0,
                            0.0,
                            DEFAULT_VIEWPORT_SIZE as f32,
                            DEFAULT_VIEWPORT_SIZE as f32,
                            false,
                        )
                        .log_err();
                }
            }
        }

        Ok(())
    }

    fn OnViewportUpdated(
        &self,
        _viewport: windows_core::Ref<'_, IDirectManipulationViewport>,
    ) -> windows_core::Result<()> {
        Ok(())
    }

    fn OnContentUpdated(
        &self,
        _viewport: windows_core::Ref<'_, IDirectManipulationViewport>,
        content: windows_core::Ref<'_, IDirectManipulationContent>,
    ) -> windows_core::Result<()> {
        let content = content.as_ref().ok_or(E_POINTER)?;

        // Get the 6-element content transform: [scale, 0, 0, scale, tx, ty]
        let mut xform = [0.0f32; 6];
        unsafe {
            content.GetContentTransform(&mut xform)?;
        }

        self.update_transform(xform);
        Ok(())
    }
}

impl DirectManipulationEventHandler {
    fn update_transform(&self, xform: [f32; 6]) {
        let scale = xform[0];
        // Keep cumulative translations in physical pixels across DPI changes.
        let x_offset = xform[4];
        let y_offset = xform[5];

        if scale == 0.0 {
            return;
        }

        let last_scale = self.last_scale.get();
        let last_x = self.last_x_offset.get();
        let last_y = self.last_y_offset.get();

        if float_equals(scale, last_scale)
            && float_equals(x_offset, last_x)
            && float_equals(y_offset, last_y)
        {
            return;
        }

        let position = self.mouse_position();
        let modifiers = current_modifiers();

        let gesture_kind = self.gesture_kind.get().after_update(last_scale, scale);
        if gesture_kind != self.gesture_kind.get() {
            self.end_gesture();
            self.gesture_kind.set(gesture_kind);
            if gesture_kind == GestureKind::Pinch {
                self.pending_events
                    .borrow_mut()
                    .push(PlatformInput::Pinch(PinchEvent {
                        position,
                        delta: 0.0,
                        rotation: Radians::default(),
                        modifiers,
                        phase: TouchPhase::Started,
                    }));
            } else {
                self.scroll_phase.set(TouchPhase::Started);
            }
        }

        match self.gesture_kind.get() {
            GestureKind::Scroll => {
                let scale_factor = self.scale_factor.get();
                let dx = (x_offset - last_x) / scale_factor;
                let dy = (y_offset - last_y) / scale_factor;
                let touch_phase = self.scroll_phase.get();
                self.scroll_phase.set(TouchPhase::Moved);
                self.pending_events
                    .borrow_mut()
                    .push(PlatformInput::Scroll(ScrollEvent {
                        position,
                        delta: ScrollDelta::Pixels(point(px(dx), px(dy))),
                        modifiers,
                        touch_phase,
                        source: ScrollSource::Pointer,
                    }));
            }
            GestureKind::Pinch => {
                let scale_delta = scale / last_scale;
                self.pending_events
                    .borrow_mut()
                    .push(PlatformInput::Pinch(PinchEvent {
                        position,
                        delta: scale_delta - 1.0,
                        rotation: Radians::default(),
                        modifiers,
                        phase: TouchPhase::Moved,
                    }));
            }
            GestureKind::None => {}
        }

        self.last_scale.set(scale);
        self.last_x_offset.set(x_offset);
        self.last_y_offset.set(y_offset);
    }
}

impl IDirectManipulationInteractionEventHandler_Impl for DirectManipulationEventHandler_Impl {
    fn OnInteraction(
        &self,
        _viewport: windows_core::Ref<'_, IDirectManipulationViewport2>,
        interaction: DIRECTMANIPULATION_INTERACTION_TYPE,
    ) -> windows_core::Result<()> {
        // Browsers update the viewport every frame between these two as well.
        let interacting = if interaction == DIRECTMANIPULATION_INTERACTION_BEGIN {
            true
        } else if interaction == DIRECTMANIPULATION_INTERACTION_END {
            false
        } else {
            return Ok(());
        };
        self.interacting.set(interacting);
        self.request_paint();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::DirectManipulationEventHandler;
    use gpui::{PlatformInput, ScrollDelta, TouchPhase, point, px};
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };
    use windows::Win32::UI::WindowsAndMessaging::GetDesktopWindow;

    #[test]
    fn scroll_delta_survives_a_scale_factor_change() {
        let scale_factor = Rc::new(Cell::new(1.0));
        let events = Rc::new(RefCell::new(Vec::new()));
        let handler = DirectManipulationEventHandler::new(
            // SAFETY: The desktop window stays alive throughout the test.
            unsafe { GetDesktopWindow() },
            scale_factor.clone(),
            Rc::new(Cell::new(true)),
            events.clone(),
        );

        let transform = |x, y| [1.0, 0.0, 0.0, 1.0, x, y];
        handler.update_transform(transform(120.0, -80.0));
        events.borrow_mut().clear();

        scale_factor.set(2.0);
        handler.update_transform(transform(124.0, -86.0));

        {
            let events = events.borrow();
            let [PlatformInput::Scroll(scroll)] = events.as_slice() else {
                panic!("expected one scroll event");
            };
            let ScrollDelta::Pixels(delta) = &scroll.delta else {
                panic!("expected a pixel delta");
            };
            assert_eq!(*delta, point(px(2.0), px(-3.0)));
            assert_eq!(scroll.touch_phase, TouchPhase::Moved);
        }

        events.borrow_mut().clear();
        scale_factor.set(1.0);
        handler.update_transform(transform(124.0, -86.0));
        assert!(events.borrow().is_empty());
    }
}
